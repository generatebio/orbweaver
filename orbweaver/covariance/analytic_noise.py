import functools

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import jit

    JAX_AVAILABLE = True
except ImportError:  # pragma: no cover
    JAX_AVAILABLE = False
    jnp = np
    jit = lambda f: f

from .extraction import _kernel_lanczos2


def _target_norms_from_indices(target_indices, N):
    """Recover normalized target coordinates ([-0.5, 0.5)) from flat indices.

    Matches ``sparse_extract``: target_grid_xyz (x, y, z order, fftshifted
    NxNxN grid) normalized as ``coord / N - 0.5``.
    """
    lin = np.arange(N)
    gz, gy, gx = np.meshgrid(lin, lin, lin, indexing="ij")
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)[target_indices]
    return grid.astype(np.float64) / N - 0.5


def _make_compact_footprint_fn(
    target_norms_jax,
    N,
    pw_norm,
    cap,
    support_width,
    noise_amplitude_flat,
):
    """Build a per-image compact-footprint function.

    Only ~n_active (≈375) of the M targets have nonzero out-of-plane weight
    for a given image; each touches 16 pixels, spanning ~520 distinct pixels.
    So the per-image noise gram is a tiny (cap × cap) computation over a
    compact central-support footprint, not a dense (M × N^2) object. We
    gather the top-``cap`` active targets, map their 16 pixels directly into
    that fixed support, densify, and gram on GPU.

    Returns a function (rotation, ctf_abs_flat) -> (act, S_h, S_a):
      act        : (cap,) global target indices (weight-sorted; padding rows
                   carry zero weight so they contribute 0).
      S_h        : (cap, support_width^2) compact Hermitian footprints.
      S_a        : (cap, support_width^2) antipodal compact footprints.
    """
    M = target_norms_jax.shape[0]
    pix_union = support_width * support_width
    center = N // 2
    support_half = support_width // 2
    off4 = jnp.arange(4)
    ar_cap = jnp.arange(cap)

    def _support_locations(pixel_ids):
        rows = pixel_ids // N
        cols = pixel_ids % N
        row_offsets = (rows - center + N // 2) % N - N // 2
        col_offsets = (cols - center + N // 2) % N - N // 2
        return (row_offsets + support_half) * support_width + col_offsets + support_half

    def compact_footprint(rotation, ctf_abs_flat):
        t = rotation @ target_norms_jax.T  # (3, M)
        row = (t[1] + 0.5) * N
        col = (t[0] + 0.5) * N
        w = jnp.maximum(0.0, 1.0 - jnp.abs(t[2]) / pw_norm)  # (M,)
        fr = jnp.floor(row)
        fc = jnp.floor(col)
        rp = ((fr[:, None] - 1 + off4[None, :]).astype(jnp.int32)) % N
        cp = ((fc[:, None] - 1 + off4[None, :]).astype(jnp.int32)) % N
        dr = jnp.abs(row[:, None] - (fr[:, None] - 1 + off4[None, :]))
        dc = jnp.abs(col[:, None] - (fc[:, None] - 1 + off4[None, :]))
        wr = _kernel_lanczos2(dr)
        wc = _kernel_lanczos2(dc)
        pid = (rp[:, :, None] * N + cp[:, None, :]).reshape(M, 16)  # (M,16)
        Lw = (wr[:, :, None] * wc[:, None, :]).reshape(M, 16) * w[:, None]
        A_all = Lw * ctf_abs_flat[pid] * noise_amplitude_flat[pid]  # (M,16), noise-weighted

        # Gather the top-`cap` active targets (largest out-of-plane weight).
        _, act = jax.lax.top_k(w, cap)  # (cap,)
        pid_c = pid[act]  # (cap,16)
        A_c = A_all[act]  # (cap,16)
        # antipodal pixels (2D FFT antipode of flat id r*N+c)
        r = pid_c // N
        c = pid_c % N
        apid_c = ((-r) % N) * N + ((-c) % N)  # (cap,16)

        loc_h = _support_locations(pid_c)  # (cap,16)
        loc_a = _support_locations(apid_c)  # (cap,16)

        # Densify footprints over the compact support and gram.
        S_h = (
            jnp.zeros((cap, pix_union), jnp.float32)
            .at[ar_cap[:, None], loc_h]
            .add(A_c.astype(jnp.float32))
        )
        S_a = (
            jnp.zeros((cap, pix_union), jnp.float32)
            .at[ar_cap[:, None], loc_a]
            .add(A_c.astype(jnp.float32))
        )
        return act, S_h, S_a

    return compact_footprint


def _make_compact_gram_fn(
    target_norms_jax,
    N,
    pw_norm,
    cap,
    support_width,
    noise_amplitude_flat,
):
    """Build the dense reference Gram from compact per-image footprints."""
    compact_footprint = _make_compact_footprint_fn(
        target_norms_jax, N, pw_norm, cap, support_width, noise_amplitude_flat
    )

    def compact_gram(rotation, ctf_abs_flat):
        act, S_h, S_a = compact_footprint(rotation, ctf_abs_flat)
        gram_herm = (S_h @ S_h.T).astype(jnp.float64)
        gram_pseudo = (S_h @ S_a.T).astype(jnp.float64)
        return act, gram_herm, gram_pseudo

    return compact_gram


class _AnalyticNoiseGramSource:
    """Reusable stream of per-image analytic noise grams."""

    def __init__(
        self,
        target_indices,
        N,
        rotations,
        ctf_params,
        pixel_size,
        noise_variance,
        image_indices=None,
        batch_size=50,
        verbose=True,
        particle_weights=None,
        noise_power=None,
    ):
        if not JAX_AVAILABLE:
            raise RuntimeError("JAX required for analytic noise term")

        self.target_indices = np.asarray(target_indices)
        self.N = int(N)
        self.rotations = np.asarray(rotations)
        self.ctf_params = ctf_params
        self.pixel_size = float(pixel_size)
        self.batch_size = int(batch_size)
        self.verbose = bool(verbose)
        self.M = len(self.target_indices)
        if noise_power is None:
            if noise_variance is None:
                raise ValueError("noise_variance or noise_power is required")
            self.P_noise = float(N) * float(N) * float(noise_variance)
            noise_amplitude = np.ones((self.N, self.N), dtype=np.float32)
        else:
            noise_power = np.asarray(noise_power, dtype=np.float64)
            if noise_power.shape != (self.N, self.N):
                raise ValueError(
                    f"noise_power must have shape {(self.N, self.N)}, got {noise_power.shape}"
                )
            if not np.all(np.isfinite(noise_power)) or np.any(noise_power < 0):
                raise ValueError("noise_power must be finite and nonnegative")
            antipode = (-np.arange(self.N)) % self.N
            antipodal_power = noise_power[np.ix_(antipode, antipode)]
            if not np.allclose(noise_power, antipodal_power, rtol=1e-5, atol=1e-8):
                raise ValueError("noise_power must be antipodally symmetric for real images")
            self.P_noise = 1.0
            noise_amplitude = np.sqrt(noise_power).astype(np.float32)
        noise_amplitude_flat = jnp.asarray(noise_amplitude.ravel())

        if image_indices is None:
            self.image_indices = np.arange(len(self.rotations))
        else:
            self.image_indices = np.asarray(image_indices)

        if particle_weights is None:
            self.particle_weights = None
        else:
            particle_weights = np.asarray(particle_weights, dtype=np.float64)
            if particle_weights.shape != (len(self.rotations),):
                raise ValueError("particle_weights must have shape (N_img,), matching rotations")
            if not np.all(np.isfinite(particle_weights)) or np.any(particle_weights < 0):
                raise ValueError("particle_weights must be finite and nonnegative")
            self.particle_weights = particle_weights

        target_norms = _target_norms_from_indices(self.target_indices, self.N)
        tn_jax = jnp.asarray(target_norms)
        pw_norm = 0.5 / self.N

        @jit
        def _active_count(rotation):
            t = rotation @ tn_jax.T
            w = jnp.maximum(0.0, 1.0 - jnp.abs(t[2]) / pw_norm)
            return jnp.sum(w > 0)

        n = len(self.image_indices)
        scan_idx = (
            self.image_indices
            if n <= 512
            else self.image_indices[np.linspace(0, n - 1, 512).astype(int)]
        )
        max_active = 0
        for i in scan_idx:
            max_active = max(
                max_active,
                int(_active_count(jnp.asarray(self.rotations[int(i)]))),
            )
        self.cap = int(min(self.M, max_active + 32))

        # Every Lanczos footprint lies within two pixels of the projected
        # target. Rotation preserves the 3D target radius, so both the
        # footprint and its Fourier antipode are confined to a central square
        # whose width is bounded independently of cap. At the low target
        # frequencies used for probes this is far smaller than the generic
        # 2*cap*16 unique-pixel bound (41^2 versus 20,896 for J25), while
        # remaining exact for targets approaching Nyquist.
        max_radius_px = float(np.max(np.linalg.norm(target_norms, axis=1))) * self.N
        support_width = min(
            self.N,
            2 * int(np.ceil(max_radius_px)) + 5,
        )
        self.support_width = support_width
        self.pix_union = support_width * support_width
        if self.verbose:
            print(
                f"    analytic noise: cap={self.cap} active targets, "
                f"pix_union={self.pix_union} (M={self.M})",
                flush=True,
            )

        compact_gram = _make_compact_gram_fn(
            tn_jax, self.N, pw_norm, self.cap, self.support_width, noise_amplitude_flat
        )
        self._batched_gram = jit(jax.vmap(compact_gram, in_axes=(0, 0)))
        compact_footprint = _make_compact_footprint_fn(
            tn_jax, self.N, pw_norm, self.cap, self.support_width, noise_amplitude_flat
        )
        self._batched_footprint = jit(jax.vmap(compact_footprint, in_axes=(0, 0)))

    def _metadata_batches(self):
        """Yield image indices and CTF arrays shared by both Gram paths."""
        from .ctf import compute_ctf_array_batch

        n = len(self.image_indices)
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            selected = self.image_indices[start:end]
            ctf_batch = compute_ctf_array_batch(
                [self.ctf_params[int(i)] for i in selected],
                (self.N, self.N),
                self.pixel_size,
            )
            ctf_abs = np.abs(ctf_batch).astype(np.float64).reshape(len(selected), -1)
            yield selected, ctf_abs

    def _report_progress(self, batch_index, end):
        n = len(self.image_indices)
        n_batches = (n + self.batch_size - 1) // self.batch_size
        progress_every = max(1, n_batches // 100)
        if self.verbose and (batch_index % progress_every == 0 or end == n):
            print(f"    analytic noise: {end}/{n} images", flush=True)

    def batches(self):
        """Yield image indices and weighted Hermitian/pseudo noise grams."""
        for batch_index, (selected, ctf_abs) in enumerate(self._metadata_batches()):
            acts, grams_h, grams_p = self._batched_gram(
                jnp.asarray(self.rotations[selected]), jnp.asarray(ctf_abs)
            )
            if self.particle_weights is not None:
                weights = jnp.asarray(self.particle_weights[selected], dtype=grams_h.dtype)
                grams_h = grams_h * weights[:, None, None]
                grams_p = grams_p * weights[:, None, None]
            yield selected, acts, grams_h, grams_p
            self._report_progress(batch_index, batch_index * self.batch_size + len(selected))

    def footprint_batches(self):
        """Yield compact footprints for fused sparse GPU accumulation."""
        for batch_index, (selected, ctf_abs) in enumerate(self._metadata_batches()):
            acts, footprints_h, footprints_a = self._batched_footprint(
                jnp.asarray(self.rotations[selected]), jnp.asarray(ctf_abs)
            )
            if self.particle_weights is None:
                weights = jnp.ones(len(selected), dtype=jnp.float64)
            else:
                weights = jnp.asarray(self.particle_weights[selected], dtype=jnp.float64)
            yield selected, acts, footprints_h, footprints_a, weights
            self._report_progress(batch_index, batch_index * self.batch_size + len(selected))


@functools.lru_cache(maxsize=None)
def _make_packed_block_scatter_fn(block_size):
    """Build one donated scatter over all active block pairs and families."""

    @functools.partial(jit, donate_argnums=(0,))
    def _scatter(
        accum,
        acts,
        grams_h,
        grams_p,
        half0,
        pair_lookup,
        target_blocks,
        target_locals,
    ):
        # Route every active target pair directly to its packed Fourier block.
        # pair_lookup is -1 for block pairs outside the current GPU batch, so
        # each cap x cap Gram is traversed once regardless of batch size.
        blocks = target_blocks[acts]
        locals_ = target_locals[acts]
        pair_ids = pair_lookup[blocks[:, :, None], blocks[:, None, :]]
        valid = pair_ids >= 0
        pair_ids = jnp.maximum(pair_ids, 0)
        local_rows = locals_[:, :, None]
        local_cols = locals_[:, None, :]

        half0 = half0[:, None, None]
        values = jnp.stack(
            (grams_h, grams_p, grams_h * half0, grams_p * half0),
            axis=0,
        )
        values = jnp.where(valid[None, ...], values, 0)

        families = jnp.arange(4, dtype=jnp.int32)[:, None, None, None]
        return accum.at[
            families,
            pair_ids[None, ...],
            local_rows[None, ...],
            local_cols[None, ...],
        ].add(values)

    return _scatter


class AnalyticNoiseBlockProvider:
    """Generate analytic noise numerators one Fourier-block batch at a time.

    The dense estimator remains useful when M is small enough to retain
    several M x M arrays. This provider makes the same calculation with
    bounded memory by revisiting the image metadata for each block batch and
    returning only the blocks that will be normalized and contracted next.
    """

    def __init__(
        self,
        target_indices,
        N,
        rotations,
        ctf_params,
        pixel_size,
        noise_variance,
        half_set_assignments,
        batch_size=50,
        verbose=True,
        particle_weights=None,
        kernel="packed",
        noise_power=None,
    ):
        self._source = _AnalyticNoiseGramSource(
            target_indices=target_indices,
            N=N,
            rotations=rotations,
            ctf_params=ctf_params,
            pixel_size=pixel_size,
            noise_variance=noise_variance,
            batch_size=batch_size,
            verbose=verbose,
            particle_weights=particle_weights,
            noise_power=noise_power,
        )
        self.half_set_assignments = np.asarray(half_set_assignments)
        if kernel not in ("packed", "sparse_cuda"):
            raise ValueError("analytic noise kernel must be 'packed' or 'sparse_cuda'")
        self.kernel = kernel
        if self.half_set_assignments.shape != (len(rotations),):
            raise ValueError("half_set_assignments must have shape (N_img,), matching rotations")
        if not np.all(np.isin(self.half_set_assignments, (0, 1))):
            raise ValueError("half_set_assignments must contain only 0 and 1")

    def compute_blocks(self, pairs, block_ranges, block_size):
        """Return full, half0, and derived half1 numerators for pairs."""
        block_size = int(block_size)
        scatter = _make_packed_block_scatter_fn(block_size)
        n_pairs = len(pairs)
        accum = jnp.zeros((4, n_pairs, block_size, block_size), dtype=jnp.float64)

        n_blocks = len(block_ranges)
        pair_lookup = np.full((n_blocks, n_blocks), -1, dtype=np.int32)
        for pair_id, (s, t) in enumerate(pairs):
            pair_lookup[s, t] = pair_id

        n_targets = max(end for _, end in block_ranges)
        target_blocks = np.empty(n_targets, dtype=np.int32)
        target_locals = np.empty(n_targets, dtype=np.int32)
        for block_id, (start, end) in enumerate(block_ranges):
            target_blocks[start:end] = block_id
            target_locals[start:end] = np.arange(end - start, dtype=np.int32)

        pair_lookup = jnp.asarray(pair_lookup)
        if self.kernel == "sparse_cuda":
            from .cuda.analytic_noise_gpu import accumulate_sparse_footprints

            for selected, acts, S_h, S_a, weights in self._source.footprint_batches():
                half0 = jnp.asarray(self.half_set_assignments[selected] == 0)
                accum = accumulate_sparse_footprints(
                    accum,
                    acts,
                    S_h,
                    S_a,
                    half0,
                    weights,
                    pair_lookup,
                )
        else:
            target_blocks = jnp.asarray(target_blocks)
            target_locals = jnp.asarray(target_locals)
            for selected, acts, grams_h, grams_p in self._source.batches():
                half0 = jnp.asarray(
                    self.half_set_assignments[selected] == 0,
                    dtype=grams_h.dtype,
                )
                accum = scatter(
                    accum,
                    acts,
                    grams_h,
                    grams_p,
                    half0,
                    pair_lookup,
                    target_blocks,
                    target_locals,
                )

        accum = np.asarray(accum)

        result = {
            kind: {family: {} for family in ("full", "half0", "half1")} for kind in ("herm", "pseudo")
        }
        scale = self._source.P_noise
        for pair_id, pair in enumerate(pairs):
            s, t = pair
            n_rows = block_ranges[s][1] - block_ranges[s][0]
            n_cols = block_ranges[t][1] - block_ranges[t][0]
            B_h = accum[0, pair_id, :n_rows, :n_cols] * scale
            B_p = accum[1, pair_id, :n_rows, :n_cols] * scale
            B_h0 = accum[2, pair_id, :n_rows, :n_cols] * scale
            B_p0 = accum[3, pair_id, :n_rows, :n_cols] * scale
            result["herm"]["full"][pair] = B_h
            result["pseudo"]["full"][pair] = B_p
            result["herm"]["half0"][pair] = B_h0
            result["pseudo"]["half0"][pair] = B_p0
            result["herm"]["half1"][pair] = B_h - B_h0
            result["pseudo"]["half1"][pair] = B_p - B_p0
        return result
