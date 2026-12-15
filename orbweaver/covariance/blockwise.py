import functools
import gc
import time

import jax
import jax.numpy as jnp
import numpy as np

from .cuda.gpu_pack import K_TOTAL_BLOCKS


def _compute_probe_weights_c64(probes, column_indices):
    """Compute (P, M) probe weights directly in complex64.

    Avoids the 8.5 GB transient peak of the complex128 path by
    computing dot products in float32 and phases in complex64.
    """
    N = probes.volume_size
    ps = probes.pixel_size
    sigma = probes.sigma

    freq_1d = np.fft.fftshift(np.fft.fftfreq(N, ps)).astype(np.float32)
    kz, ky, kx = np.meshgrid(freq_1d, freq_1d, freq_1d, indexing="ij")
    freq_grid = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=-1)
    freq_K = freq_grid[column_indices]
    del kz, ky, kx, freq_grid

    r2 = np.sum(freq_K**2, axis=1)
    envelope_K = np.exp(-2 * np.pi**2 * sigma**2 * r2).astype(np.float32)

    positions = probes.positions.astype(np.float32)
    dot = positions @ freq_K.T
    phases = np.exp(np.complex64(-2j * np.pi) * dot)
    del dot

    return envelope_K[np.newaxis, :] * phases


def _auto_block_size(gpu_memory_bytes, N_chunk, n_families=2, P=0):
    """Compute optimal M_block_size from available GPU memory.

    Finds the largest block size where at least 1 pair fits per batch,
    accounting for packed blocks, accumulators, contraction, and workspace.

    Parameters
    ----------
    gpu_memory_bytes : int
        Total GPU memory in bytes.
    N_chunk : int
        Images per chunk.
    n_families : int
        Number of accumulator families (2 for full+half, 1 for single-set).
    P : int
        Number of probes (for contraction memory estimate).

    Returns
    -------
    M_block_size : int
    """
    gpu_avail = int(gpu_memory_bytes * 0.70)

    # Binary search for largest M_block where 1 pair fits with A=2 active blocks
    lo, hi = 1000, 33000
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        # Per pair: n_families × (B complex64 + Bp complex64 + H float32)
        pair_accum = mid**2 * 20 * n_families
        # Packed blocks: n_families × A × N_chunk × M_block × 12
        A_typical = 2
        packed = n_families * A_typical * N_chunk * mid * 12
        # Contraction phase: Ws(P,M) + Wt(P,M) + Wt_c(P,M) + Sig(M,M) + Sigp(M,M) + outputs(P,P)
        contraction = 3 * P * mid * 8 + 2 * mid**2 * 8 + 2 * P * P * 16
        # Workspace for matmul intermediates
        workspace = 6 * mid**2 * 8
        total = pair_accum + packed + workspace + contraction + int(2e9)
        if total <= gpu_avail:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _get_gpu_memory():
    """Get usable GPU memory for JAX allocations.

    Returns JAX's pool size (bytes_limit), which is what's actually available
    for device allocations. This is typically ~75% of physical GPU memory.
    Using physical memory (nvidia-smi) overestimates available space and
    causes OOM when block/batch schedules are too aggressive.
    """
    try:
        devices = jax.devices("gpu")
        if devices:
            stats = devices[0].memory_stats()
            if stats and "bytes_limit" in stats:
                return int(stats["bytes_limit"])
    except Exception:
        pass
    # Fallback: nvidia-smi physical memory × 0.75 (JAX default pre-allocation)
    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return int(int(result.stdout.strip().split("\n")[0]) * 1024 * 1024 * 0.75)
    except Exception:
        pass
    return int(18e9)


@functools.partial(jax.jit, donate_argnums=(0, 1, 2))
def _accum_pair(B, Bp, H, mu_s, mu_t, h_s, h_t):
    """Accumulate one pair's matmul into B/Bp/H on GPU.

    donate_argnums=(0,1,2) tells XLA to reuse the input B/Bp/H buffers
    for the output via input_output_alias, avoiding new GPU allocations
    each iteration. Without donation, 50 iterations pile up ~150
    unreleased buffers (pinned by async ops) and the GPU OOMs.
    """
    B = B + mu_s.T @ jnp.conj(mu_t)
    Bp = Bp + mu_s.T @ mu_t
    H = H + h_s.T @ h_t
    return B, Bp, H


def _download_normalize_contract(
    Bf,
    Bpf,
    Hf,
    Bh,
    Bph,
    Hh,
    pairs,
    block_ranges,
    W_K_c64,
    noise_diagonal,
    C_full,
    C_h0,
    C_h1,
    verbose=True,
    sigma_k_writer=None,
    h_min=5.0,
    noise_matrix=None,
    noise_block_provider=None,
    noise_diagnostics=None,
    M_block_size=None,
    component_diagnostics=None,
    contract_probe_covariance=True,
    common_halfset_support=False,
    fourier_fsc_accum=None,
):
    """Download accumulators from GPU, normalize, and contract on GPU.

    Phase A: block_until_ready → download to CPU → free GPU
    Phase B: normalize Σ=B/H on CPU → upload Sig+W to fresh GPU →
             matmul W@Σ@W^T → download P×P result

    Per-cell H-masking (h_min): entries (k, l) with H_kl < h_min are
    zeroed out in Σ_K *after* all corrections (noise diagonal, etc) and
    before contraction. By default the threshold is applied separately
    to each family. With common_halfset_support, an entry is retained in
    all three families only when both half sets satisfy the threshold.
    This makes full and half-set matrices use the same finite-data
    Fourier-pair support.

    The contracted W Σ_masked W^T is consistent (mask coverage tends to
    1 as N grows past every pair's threshold) but biased at finite N
    relative to W Σ_true W^T. The bias is "we don't know what we don't
    measure" — entries with H < h_min are reported as 0 covariance, not
    as their (high-variance) sample estimate.

    Modifies C_full, C_h0, C_h1 in-place. If sigma_k_writer is provided,
    each block of Σ_K is also streamed to the zarr store before being
    contracted (raw + noise-corrected, for full + half0 + half1). Dense
    analytic noise can be supplied through noise_matrix. The bounded-memory
    path instead supplies noise_block_provider, which generates only the
    current block batch after the empirical accumulators leave the GPU.
    """
    if noise_matrix is not None and noise_block_provider is not None:
        raise ValueError("noise_matrix and noise_block_provider are mutually exclusive")

    # Phase A: synchronize + download (one pair at a time to limit GPU peak)
    for st in pairs:
        Bf[st].block_until_ready()

    if verbose:
        print(f"    Downloading accumulators...", flush=True)

    cpu_accum = {}
    for s, t in pairs:
        M_s = block_ranges[s][1] - block_ranges[s][0]
        M_t = block_ranges[t][1] - block_ranges[t][0]
        acc = {}
        acc["Bf"] = np.array(Bf[(s, t)], dtype=np.complex64)[:M_s, :M_t]
        del Bf[(s, t)]
        acc["Bpf"] = np.array(Bpf[(s, t)], dtype=np.complex64)[:M_s, :M_t]
        del Bpf[(s, t)]
        acc["Hf"] = np.array(Hf[(s, t)], dtype=np.float32)[:M_s, :M_t]
        del Hf[(s, t)]
        acc["Bh"] = np.array(Bh[(s, t)], dtype=np.complex64)[:M_s, :M_t]
        del Bh[(s, t)]
        acc["Bph"] = np.array(Bph[(s, t)], dtype=np.complex64)[:M_s, :M_t]
        del Bph[(s, t)]
        acc["Hh"] = np.array(Hh[(s, t)], dtype=np.float32)[:M_s, :M_t]
        del Hh[(s, t)]
        cpu_accum[(s, t)] = acc

    del Bf, Bpf, Hf, Bh, Bph, Hh
    gc.collect()

    noise_blocks = None
    if noise_block_provider is not None:
        if M_block_size is None:
            raise ValueError("M_block_size is required with noise_block_provider")
        if verbose:
            print("    Accumulating analytic noise for current blocks...", flush=True)
        noise_blocks = noise_block_provider.compute_blocks(pairs, block_ranges, M_block_size)
    else:
        jax.clear_caches()

    if verbose:
        print(f"    GPU cleared. Contracting...", flush=True)

    # Phase B: normalize on CPU, contract on GPU
    for s, t in pairs:
        s_start, s_end = block_ranges[s]
        t_start, t_end = block_ranges[t]
        M_s = s_end - s_start
        M_t = t_end - t_start
        acc = cpu_accum[(s, t)]

        B_h1 = acc["Bf"] - acc["Bh"]
        Bp_h1 = acc["Bpf"] - acc["Bph"]
        H_h1 = acc["Hf"] - acc["Hh"]
        common_lowH = None
        if common_halfset_support and h_min > 0:
            common_lowH = (acc["Hh"] < h_min) | (H_h1 < h_min)

        Ws_np = np.conj(W_K_c64[:, s_start:s_end])
        Wt_np = W_K_c64[:, t_start:t_end]
        Wt_c_np = np.conj(W_K_c64[:, t_start:t_end])

        # Stash the half-set Σ_K blocks (fully corrected + masked) for the
        # Fourier-space diagonal-band FSC, accumulated after the family loop.
        fsc_blocks = {} if fourier_fsc_accum is not None else None

        for B_np, Bp_np, H_np, C_acc, family in [
            (acc["Bf"], acc["Bpf"], acc["Hf"], C_full, "full"),
            (acc["Bh"], acc["Bph"], acc["Hh"], C_h0, "half0"),
            (B_h1, Bp_h1, H_h1, C_h1, "half1"),
        ]:
            denom = np.maximum(H_np, 1e-8)
            Sig = (B_np / denom).astype(np.complex64)
            Sigp = (Bp_np / denom).astype(np.complex64)

            lowH = common_lowH if common_lowH is not None else ((H_np < h_min) if h_min > 0 else None)

            if sigma_k_writer is not None:
                # raw_herm / raw_pseudo are saved *before* the noise
                # correction, but with the H-mask already applied so
                # the on-disk Σ is what gets contracted (no surprises
                # for downstream consumers). Mask-only-no-noise.
                if lowH is not None:
                    raw_h = Sig.copy()
                    raw_p = Sigp.copy()
                    raw_h[lowH] = 0
                    raw_p[lowH] = 0
                else:
                    raw_h, raw_p = Sig, Sigp
                sigma_k_writer.write_block(
                    family, "raw_herm", (s_start, s_end), (t_start, t_end), raw_h
                )
                sigma_k_writer.write_block(
                    family, "raw_pseudo", (s_start, s_end), (t_start, t_end), raw_p
                )
                del raw_h, raw_p

            # Apply corrections (noise subtraction) before the H-mask so the
            # mask is the final word — corrections cannot resurrect masked
            # entries.
            Sig_n = None
            Sigp_n = None
            if noise_matrix is not None:
                # Full (dense, CTF-colored, off-diagonal) analytic noise
                # Sigma_K, per family. Noise Sigma_K = B_noise / H, so we
                # divide each family's noise numerator by the same H before
                # subtracting. Real-valued volumes require BOTH the Hermitian
                # (from <mu mu^H>) and pseudo (from <mu mu^T>, antipodal
                # coupling) noise terms — the pseudo term is as large as the
                # Hermitian one, and omitting it leaves the leading modes
                # corrupted at low SNR.
                Bn = noise_matrix["herm"][family][s_start:s_end, t_start:t_end]
                Bpn = noise_matrix["pseudo"][family][s_start:s_end, t_start:t_end]
                Sig_n = (Bn / denom).astype(np.complex64)
                Sigp_n = (Bpn / denom).astype(np.complex64)
                Sig = Sig - Sig_n
                Sigp = Sigp - Sigp_n
            elif noise_blocks is not None:
                Bn = noise_blocks["herm"][family][(s, t)]
                Bpn = noise_blocks["pseudo"][family][(s, t)]
                Sig_n = (Bn / denom).astype(np.complex64)
                Sigp_n = (Bpn / denom).astype(np.complex64)
                Sig = Sig - Sig_n
                Sigp = Sigp - Sigp_n
            elif noise_diagonal is not None and s == t:
                nd = noise_diagonal[s_start:s_end].astype(np.float32)
                np.fill_diagonal(Sig, np.diag(Sig) - nd)
                np.fill_diagonal(Sigp, np.diag(Sigp) - nd)

            if lowH is not None:
                Sig[lowH] = 0
                Sigp[lowH] = 0

            if fsc_blocks is not None and family in ("half0", "half1"):
                fsc_blocks[family] = (Sig.copy(), Sigp.copy())

            if sigma_k_writer is not None:
                sigma_k_writer.write_block(family, "herm", (s_start, s_end), (t_start, t_end), Sig)
                sigma_k_writer.write_block(family, "pseudo", (s_start, s_end), (t_start, t_end), Sigp)

            if contract_probe_covariance:
                Sig_g = jax.device_put(Sig)
                Sigp_g = jax.device_put(Sigp)
                Ws_g = jax.device_put(Ws_np)
                Wt_g = jax.device_put(Wt_np)
                Wt_c_g = jax.device_put(Wt_c_np)

                ch = Ws_g @ Sig_g @ Wt_g.T
                cp = Ws_g @ Sigp_g @ Wt_c_g.T

                ch_np = np.array(ch, dtype=np.complex128)
                cp_np = np.array(cp, dtype=np.complex128)

                del Sig_g, Sigp_g, Ws_g, Wt_g, Wt_c_g, ch, cp

                if s == t:
                    C_acc += 0.5 * np.real(ch_np) + 0.5 * np.real(cp_np)
                else:
                    C_acc += 0.5 * np.real(ch_np + np.conj(ch_np).T)
                    C_acc += 0.5 * np.real(cp_np + cp_np.T)

                if component_diagnostics is not None:
                    factor = 0.5 if s == t else 1.0
                    component_diagnostics[family]["hermitian_diagonal"] += factor * np.real(
                        np.diag(ch_np)
                    )
                    component_diagnostics[family]["pseudo_diagonal"] += factor * np.real(np.diag(cp_np))

            if (
                family == "full"
                and noise_diagnostics is not None
                and Sig_n is not None
                and contract_probe_covariance
            ):
                if s == t:
                    noise_diagnostics["H_diagonal"][s_start:s_end] = np.diag(H_np)

                Sig_n_g = jax.device_put(Sig_n)
                Sigp_n_g = jax.device_put(Sigp_n)
                Ws_h_g = jax.device_put(Ws_np)
                Wt_h_g = jax.device_put(Wt_np)
                Ws_p_g = jax.device_put(Ws_np)
                Wt_p_g = jax.device_put(Wt_c_np)

                noise_h = np.array(
                    Ws_h_g @ Sig_n_g @ Wt_h_g.T,
                    dtype=np.complex128,
                )
                noise_p = np.array(
                    Ws_p_g @ Sigp_n_g @ Wt_p_g.T,
                    dtype=np.complex128,
                )
                del Sig_n_g, Sigp_n_g, Ws_h_g, Wt_h_g, Ws_p_g, Wt_p_g

                C_noise = noise_diagnostics["C_noise"]
                if s == t:
                    C_noise += 0.5 * np.real(noise_h) + 0.5 * np.real(noise_p)
                    if "hermitian_diagonal" in noise_diagnostics:
                        noise_diagnostics["hermitian_diagonal"] += 0.5 * np.real(np.diag(noise_h))
                        noise_diagnostics["pseudo_diagonal"] += 0.5 * np.real(np.diag(noise_p))
                else:
                    C_noise += 0.5 * np.real(noise_h + np.conj(noise_h).T)
                    C_noise += 0.5 * np.real(noise_p + noise_p.T)
                    if "hermitian_diagonal" in noise_diagnostics:
                        noise_diagnostics["hermitian_diagonal"] += np.real(np.diag(noise_h))
                        noise_diagnostics["pseudo_diagonal"] += np.real(np.diag(noise_p))

        if fsc_blocks is not None and "half0" in fsc_blocks and "half1" in fsc_blocks:
            Sig_h0, Sigp_h0 = fsc_blocks["half0"]
            Sig_h1, Sigp_h1 = fsc_blocks["half1"]
            fourier_fsc_accum.accumulate_block(
                s_start, s_end, t_start, t_end, Sig_h0, Sig_h1, Sigp_h0, Sigp_h1
            )

    del cpu_accum
    if noise_blocks is not None:
        del noise_blocks


def _build_batch_schedule(T, M_block_size, N_chunk, gpu_memory_bytes, n_families=2, P=0):
    """Build pair batches that fit in GPU memory.

    Parameters
    ----------
    T : int
        Number of blocks.
    M_block_size : int
        Block width.
    N_chunk : int
        Images per chunk.
    gpu_memory_bytes : int
        Total GPU memory.
    n_families : int
        Accumulator families (2 for full+half, 1 for single-set).
    P : int
        Number of probes (for contraction memory estimate).

    Returns
    -------
    batches : list of list of (s, t) tuples
    """
    pair_accum_bytes = M_block_size**2 * 20 * n_families
    per_block_packed = N_chunk * M_block_size * 12 * n_families
    workspace = 6 * M_block_size**2 * 8
    contraction = 3 * P * M_block_size * 8 + 2 * M_block_size**2 * 8 + 2 * P * P * 16
    gpu_avail = int(gpu_memory_bytes * 0.70) - workspace - contraction - int(2e9)

    batches = []
    current = []
    for s in range(T):
        for t in range(s, T):
            trial = current + [(s, t)]
            trial_A = len(set(s2 for s2, t2 in trial) | set(t2 for s2, t2 in trial))
            trial_packed = trial_A * per_block_packed
            trial_accum = len(trial) * pair_accum_bytes
            if trial_packed + trial_accum > gpu_avail and current:
                batches.append(current)
                current = [(s, t)]
            else:
                current = trial
    if current:
        batches.append(current)
    return batches


def blockwise_contraction_with_halfsets(
    extraction,
    col_info,
    probes,
    half_set_assignments,
    M_block_size=None,
    N_chunk=10000,
    noise_diagonal=None,
    noise_matrix=None,
    verbose=True,
    sigma_k_writer=None,
    h_min=5.0,
    noise_block_provider=None,
    noise_diagnostics=None,
    component_diagnostics=None,
    target_mask=None,
    contract_probe_covariance=True,
    common_halfset_support=False,
    fourier_fsc_accum=None,
):
    """Compute full + half-set probe covariances in a single pass.

    Uses the CUDA FFI sparse pack kernel to upload sparse CSR data
    directly to GPU and scatter into dense blocks. Accumulates full
    and half0 simultaneously with buffer-donated JAX accumulators.
    Half1 = full - half0 at the raw accumulator level (exact).

    Parameters
    ----------
    extraction : dict
        Keys: offsets, col_indices, mu_data, h_data.
    col_info : ColumnInfo
        Selected frequency columns.
    probes : GaussianProbeSet
        Probe set for contraction.
    half_set_assignments : (N,) int array, values 0 or 1
    M_block_size : int or None
        Block size for M×M decomposition. None = auto-detect from GPU.
    N_chunk : int
        Images per chunk (default 10000).
    noise_diagonal : (M,) optional
        Noise bias to subtract from diagonal of Sigma_K.
    noise_block_provider : optional
        Analytic-noise provider that generates only the current Fourier
        block batch. Mutually exclusive with noise_matrix.
    noise_diagnostics : dict, optional
        Mutable accumulators with C_noise (P, P) and H_diagonal (M,).
    verbose : bool
        Print progress.
    sigma_k_writer : SigmaKZarrWriter, optional
        If provided, each (s, t) M-block of Σ_K is streamed to a zarr
        store (raw + noise-corrected, for full + half0 + half1). The
        caller is responsible for constructing the writer with the same
        M_block_size used here.
    h_min : float, default 5.0
        Per-cell H threshold. Σ_K entries (k,l) where H_kl < h_min are
        zeroed before contraction. Same threshold applied separately to
        each family using its own H matrix. Set to 0 to disable.
    common_halfset_support : bool, default False
        Require each retained Fourier pair to pass h_min in both half sets,
        and apply that common mask to full, half0, and half1.

    Returns
    -------
    C_full, C_h0, C_h1 : (P, P) real probe covariance matrices
    """
    from .cuda.gpu_pack import FixedNnzScratch, gpu_pack_masked_dual

    offsets = extraction["offsets"]
    col_indices = extraction["col_indices"]
    mu_data = extraction["mu_data"]
    h_data = extraction["h_data"]

    if isinstance(col_indices, np.memmap):
        if verbose:
            print("    Loading col_indices into RAM...", flush=True)
        col_indices = np.array(col_indices)

    M = col_info.n_columns
    N_total = len(offsets) - 1
    P = probes.n_probes

    if verbose:
        print("    Computing probe weights (c64)...", flush=True)
    W_K_c64 = _compute_probe_weights_c64(probes, col_info.indices)
    if target_mask is not None:
        target_mask = np.asarray(target_mask, dtype=bool)
        if target_mask.shape != (M,):
            raise ValueError(f"target_mask must have shape {(M,)}")
        W_K_c64[:, ~target_mask] = 0

    # Auto-detect block size
    if M_block_size is None:
        gpu_mem = _get_gpu_memory()
        M_block_size = _auto_block_size(gpu_mem, N_chunk, n_families=2, P=P)
        if verbose:
            print(f"    Auto block size: {M_block_size} (GPU: {gpu_mem / 1e9:.0f} GB)", flush=True)

    # Block layout
    M_padded = ((M + M_block_size - 1) // M_block_size) * M_block_size
    T = M_padded // M_block_size
    block_ranges = [(b * M_block_size, min((b + 1) * M_block_size, M)) for b in range(T)]
    n_pairs = T * (T + 1) // 2
    n_chunks = (N_total + N_chunk - 1) // N_chunk

    # Batch schedule
    gpu_mem = _get_gpu_memory()
    batches = _build_batch_schedule(
        T, M_block_size, N_chunk, gpu_mem, n_families=2, P=P if contract_probe_covariance else 0
    )

    # Half-set mask
    half0_mask = half_set_assignments == 0

    if verbose:
        print(
            f"    M={M} (padded {M_padded}), T={T}, pairs={n_pairs}, N={N_total}, chunks={n_chunks}",
            flush=True,
        )
        print(f"    Batches: {len(batches)} (full+half0, half1 by subtraction)", flush=True)

    # Pre-compute max nnz for scratch (once, not per batch)
    max_nnz = 0
    for ci in range(n_chunks):
        c0 = ci * N_chunk
        c1 = min(c0 + N_chunk, N_total)
        max_nnz = max(max_nnz, int(offsets[c1]) - int(offsets[c0]))
    scratch = FixedNnzScratch.allocate(max_nnz)

    # Result accumulators
    if contract_probe_covariance:
        C_full = np.zeros((P, P), dtype=np.float64)
        C_h0 = np.zeros((P, P), dtype=np.float64)
        C_h1 = np.zeros((P, P), dtype=np.float64)
    else:
        if sigma_k_writer is None:
            raise ValueError("sigma_k_writer is required when probe contraction is disabled")
        C_full = C_h0 = C_h1 = None

    t0 = time.time()
    pairs_done = 0

    if T > K_TOTAL_BLOCKS:
        raise ValueError(
            f"T={T} M-blocks exceeds kernel ceiling K_TOTAL_BLOCKS="
            f"{K_TOTAL_BLOCKS}. Bump kTotalBlocks in gpu_pack.cu (and "
            f"K_TOTAL_BLOCKS in gpu_pack.py) and recompile libgpu_pack.so."
        )

    for batch_idx, pairs in enumerate(batches):
        active_global = sorted(set(s for s, t in pairs) | set(t for s, t in pairs))
        A = len(active_global)
        # active_lut is padded to K_TOTAL_BLOCKS (CUDA kernel requires this
        # exact shape); only the first T entries are meaningful, slots [T:]
        # stay -1 and are ignored by the kernel's out-of-range guard.
        active_lut = np.full(K_TOTAL_BLOCKS, -1, dtype=np.int16)
        for a, g in enumerate(active_global):
            active_lut[g] = a

        # Fresh GPU accumulators (donation invalidates per-call)
        Bf = {st: jnp.zeros((M_block_size, M_block_size), dtype=jnp.complex64) for st in pairs}
        Bpf = {st: jnp.zeros_like(Bf[pairs[0]]) for st in pairs}
        Hf = {st: jnp.zeros((M_block_size, M_block_size), dtype=jnp.float32) for st in pairs}
        Bh = {st: jnp.zeros((M_block_size, M_block_size), dtype=jnp.complex64) for st in pairs}
        Bph = {st: jnp.zeros_like(Bh[pairs[0]]) for st in pairs}
        Hh = {st: jnp.zeros((M_block_size, M_block_size), dtype=jnp.float32) for st in pairs}

        t_batch = time.time()

        for ci in range(n_chunks):
            c0 = ci * N_chunk
            c1 = min(c0 + N_chunk, N_total)
            n_rows = c1 - c0

            # Contiguous CSR slice
            p0 = int(offsets[c0])
            p1 = int(offsets[c1])
            chunk_cols = col_indices[p0:p1]
            chunk_mu = mu_data[p0:p1]
            chunk_h = h_data[p0:p1]
            chunk_offs = (offsets[c0 : c1 + 1] - p0).astype(np.int64)
            chunk_mask = half0_mask[c0:c1]

            # Pad last chunk for static shapes
            if n_rows < N_chunk:
                pad = N_chunk - n_rows
                chunk_offs = np.concatenate([chunk_offs, np.full(pad, chunk_offs[-1], dtype=np.int64)])
                chunk_mask = np.concatenate([chunk_mask, np.zeros(pad, dtype=np.bool_)])

            s_cols, s_mu, s_h = scratch.copy_from(chunk_cols, chunk_mu, chunk_h)

            # GPU pack: sparse upload + scatter on device
            mu_f_dev, h_f_dev, mu_h_dev, h_h_dev = gpu_pack_masked_dual(
                chunk_offs, s_cols, s_mu, s_h, active_lut, chunk_mask, A=A, block_size=M_block_size
            )

            # Accumulate (static shapes, buffer donation)
            for s, t in pairs:
                a_s = active_lut[s]
                a_t = active_lut[t]

                ms_f = mu_f_dev[a_s]
                hs_f = h_f_dev[a_s]
                mt_f = mu_f_dev[a_t] if s != t else ms_f
                ht_f = h_f_dev[a_t] if s != t else hs_f

                Bf[(s, t)], Bpf[(s, t)], Hf[(s, t)] = _accum_pair(
                    Bf[(s, t)], Bpf[(s, t)], Hf[(s, t)], ms_f, mt_f, hs_f, ht_f
                )

                ms_h = mu_h_dev[a_s]
                hs_h = h_h_dev[a_s]
                mt_h = mu_h_dev[a_t] if s != t else ms_h
                ht_h = h_h_dev[a_t] if s != t else hs_h

                Bh[(s, t)], Bph[(s, t)], Hh[(s, t)] = _accum_pair(
                    Bh[(s, t)], Bph[(s, t)], Hh[(s, t)], ms_h, mt_h, hs_h, ht_h
                )

            del ms_f, hs_f, mt_f, ht_f, ms_h, hs_h, mt_h, ht_h
            del mu_f_dev, h_f_dev, mu_h_dev, h_h_dev

            if verbose and (ci % 10 == 0 or ci < 3):
                print(f"      chunk {ci}/{n_chunks}", flush=True)

        # Download → clear GPU → contract
        _download_normalize_contract(
            Bf,
            Bpf,
            Hf,
            Bh,
            Bph,
            Hh,
            pairs,
            block_ranges,
            W_K_c64,
            noise_diagonal,
            C_full,
            C_h0,
            C_h1,
            verbose=verbose,
            sigma_k_writer=sigma_k_writer,
            h_min=h_min,
            noise_matrix=noise_matrix,
            noise_block_provider=noise_block_provider,
            noise_diagnostics=noise_diagnostics,
            component_diagnostics=component_diagnostics,
            M_block_size=M_block_size,
            contract_probe_covariance=contract_probe_covariance,
            common_halfset_support=common_halfset_support,
            fourier_fsc_accum=fourier_fsc_accum,
        )

        pairs_done += len(pairs)
        elapsed = time.time() - t0
        bt = time.time() - t_batch
        rate = pairs_done / elapsed if elapsed > 0 else 0
        eta = (n_pairs - pairs_done) / rate if rate > 0 else 0
        if verbose:
            print(
                f"      batch {batch_idx + 1}/{len(batches)} "
                f"({len(pairs)} pairs, {bt:.0f}s) "
                f"— {pairs_done}/{n_pairs} ({100 * pairs_done / n_pairs:.0f}%) "
                f"[{elapsed:.0f}s, ~{eta:.0f}s left]",
                flush=True,
            )

    return C_full, C_h0, C_h1
