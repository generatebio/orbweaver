import os
import time
from typing import Dict

import jax.numpy as jnp
import mrcfile
import numpy as np
from jax import jit, vmap

from .ctf import compute_ctf_array_batch
from .indices import vec_indices_to_vol_coords_batch
from .residuals import compute_residuals_batch, fft_images


def _corner_noise_accum(images, box_size, corner_radius, noise_sum, noise_count):
    """Accumulate noise variance from image corners (real space).

    Pixels outside a circular mask of radius corner_radius * (N/2) are
    pure noise (no particle signal). Their variance gives an unbiased
    estimate of the noise level.

    Modifies noise_sum and noise_count in-place (they're mutable
    numpy scalars passed by reference via 0-d arrays, but here we
    return the updated values since Python floats aren't mutable).
    """
    N = box_size
    half = N // 2
    y, x = np.ogrid[-half : N - half, -half : N - half]
    r2 = x * x + y * y
    corner_mask = r2 > (corner_radius * half) ** 2
    n_corner = corner_mask.sum()

    if n_corner == 0:
        return noise_sum, noise_count

    for img in images:
        corner_pixels = img[corner_mask]
        noise_sum += float(np.sum(corner_pixels**2))
        noise_count += n_corner

    return noise_sum, noise_count


def _kernel_lanczos2(d):
    """Lanczos-2 1D kernel.

    L(d) = sinc(d) * sinc(d/2) for |d| < 2, else 0.
    Support: [-2, 2], 4 pixels.
    """
    d = jnp.abs(d)
    val = jnp.sinc(d) * jnp.sinc(d / 2.0)
    return jnp.where(d < 1e-7, 1.0, jnp.where(d < 2.0, val, 0.0))


def _interp_2d(image_2d, row_coords, col_coords):
    """2D Lanczos-2 interpolation on a single image.

    Parameters
    ----------
    image_2d : jnp.ndarray
        (N, N) 2D image (complex or real)
    row_coords : jnp.ndarray
        (M,) row coordinates (fractional pixels)
    col_coords : jnp.ndarray
        (M,) column coordinates (fractional pixels)

    Returns
    -------
    values : jnp.ndarray
        (M,) interpolated values
    """
    N = image_2d.shape[0]
    support = 4
    half = 2

    r_base = jnp.floor(row_coords).astype(jnp.int32) - (half - 1)
    c_base = jnp.floor(col_coords).astype(jnp.int32) - (half - 1)
    offsets = jnp.arange(support)

    r_pixels = r_base[:, None] + offsets[None, :]
    c_pixels = c_base[:, None] + offsets[None, :]

    d_row = jnp.abs(row_coords[:, None] - r_pixels.astype(jnp.float32))
    d_col = jnp.abs(col_coords[:, None] - c_pixels.astype(jnp.float32))

    w_row = _kernel_lanczos2(d_row)
    w_col = _kernel_lanczos2(d_col)

    # Wrap around (periodic boundary)
    r_pixels = r_pixels % N
    c_pixels = c_pixels % N

    pixels = image_2d[r_pixels[:, :, None], c_pixels[:, None, :]]
    return jnp.einsum("mij,mi,mj->m", pixels, w_row, w_col)


@jit
def _extract_single(r_ctf_2d, ctf2_2d, rotation, target_norms):
    """Extract M Fourier values from a single image using decomposed kernel.

    Parameters
    ----------
    r_ctf_2d : jnp.ndarray
        (N, N) conj(CTF) * residual_ft for this image
    ctf2_2d : jnp.ndarray
        (N, N) |CTF|^2 for this image
    rotation : jnp.ndarray
        (3, 3) rotation matrix for this image
    target_norms : jnp.ndarray
        (M, 3) normalized target coordinates (range [-0.5, 0.5))

    Returns
    -------
    r_vals : jnp.ndarray
        (M,) complex extracted residual values
    h_vals : jnp.ndarray
        (M,) real extracted CTF^2 values
    d_perp : jnp.ndarray
        (M,) absolute perpendicular distances
    """
    N_img = r_ctf_2d.shape[0]

    # Project 3D targets into image frame
    t_img = rotation @ target_norms.T  # (3, M)
    d_perp = t_img[2]

    # In-plane pixel coordinates
    row_coords = (t_img[1] + 0.5) * N_img
    col_coords = (t_img[0] + 0.5) * N_img

    # Lanczos-2 interpolation in-plane
    r_vals = _interp_2d(r_ctf_2d, row_coords, col_coords)
    h_vals = _interp_2d(ctf2_2d, row_coords, col_coords)

    return r_vals, jnp.real(h_vals), jnp.abs(d_perp)


@jit
def _extract_batch(r_ctf_batch, ctf2_batch, rotations, target_norms):
    """Vectorized extraction over a batch of images.

    Parameters
    ----------
    r_ctf_batch : jnp.ndarray
        (K, N, N) conj(CTF) * residual_ft batch
    ctf2_batch : jnp.ndarray
        (K, N, N) |CTF|^2 batch
    rotations : jnp.ndarray
        (K, 3, 3) rotation matrices
    target_norms : jnp.ndarray
        (M, 3) normalized target coordinates

    Returns
    -------
    r_vals : jnp.ndarray
        (K, M) complex extracted residual values
    h_vals : jnp.ndarray
        (K, M) real extracted CTF^2 values
    d_perp : jnp.ndarray
        (K, M) absolute perpendicular distances
    """

    def f(r, c, rot):
        return _extract_single(r, c, rot, target_norms)

    return vmap(f)(r_ctf_batch, ctf2_batch, rotations)


def sparse_extract(
    col_info,
    rotations,
    ctf_params,
    mrcs_path,
    mean_ft,
    box_size,
    pixel_size,
    n_total,
    batch_size=50,
    output_dir=None,
    mrcs_indices=None,
    estimate_corner_noise=False,
    corner_radius=0.85,
    perpendicular_half_width_voxels=0.5,
    residualized_mean_map=False,
    residual_mean_scale=1.0,
):
    """Extract Fourier values at M targets for all images, save as sparse CSR.

    For each image, only entries where the perpendicular weight w > 0 are
    stored. This exploits ~95% sparsity at pw=0.5.

    Parameters
    ----------
    col_info : ColumnInfo
        Selected frequency columns (indices, n_columns, etc.)
    rotations : np.ndarray
        (N, 3, 3) rotation matrices for all images
    ctf_params : list
        CTF parameters for all images
    mrcs_path : str or Path
        Path to MRCS stack file
    mean_ft : np.ndarray
        (N_vol, N_vol, N_vol) complex mean volume in Fourier space (DC-centered)
    box_size : int
        Volume/image box size
    pixel_size : float
        Pixel size in Angstroms
    n_total : int
        Total number of images to process
    batch_size : int
        Images per GPU batch (default 50)
    output_dir : str or Path, optional
        If provided, save CSR arrays as .npy files
    mrcs_indices : np.ndarray, optional
        (N,) sorted global image indices into the MRCS file. Use when
        rotations/ctf_params correspond to a subset of the MRCS stack.
        If None, reads images 0..n_total-1 sequentially.
    perpendicular_half_width_voxels : float
        Half-width of the triangular slice-proximity kernel in 3D Fourier
        grid voxels. The production default is 0.5.
    residualized_mean_map : bool
        Provenance flag recording whether ``mean_ft`` is the supplied mean
        map rather than zero. This does not change the calculation directly.
    residual_mean_scale : float
        Provenance value recording the scale applied to the supplied mean map.

    Returns
    -------
    extraction : dict
        Keys: 'offsets', 'col_indices', 'mu_data', 'h_data', 'stats'
        - offsets: (N+1,) int64 CSR row pointers
        - col_indices: (nnz,) int32 column indices
        - mu_data: (nnz,) complex64 weighted residual values
        - h_data: (nnz,) float32 weighted CTF^2 values
        - stats: dict with extraction statistics
    """
    M = col_info.n_columns
    N_vol = box_size

    # Compute normalized 3D target coordinates
    coords_zyx = vec_indices_to_vol_coords_batch(col_info.indices, N_vol)
    target_grid_xyz = coords_zyx[:, [2, 1, 0]]
    target_norms = (target_grid_xyz / N_vol - 0.5).astype(np.float32)
    target_norms_jax = jnp.array(target_norms)
    if perpendicular_half_width_voxels <= 0:
        raise ValueError("perpendicular_half_width_voxels must be positive")
    pw_norm_jax = jnp.float32(perpendicular_half_width_voxels / N_vol)

    # Corner noise accumulation
    corner_noise_sum = np.float64(0.0)
    corner_noise_count = np.int64(0)

    # CSR accumulation — when output_dir is given, write progressively
    # to disk (binary files) to avoid holding the full CSR in memory.
    # This is critical for large extractions (e.g. 500k images x 65k
    # frequencies) that would otherwise exceed available RAM.
    disk_stream = output_dir is not None
    offsets_list = [np.int64(0)]

    if disk_stream:
        os.makedirs(output_dir, exist_ok=True)
        col_f = open(os.path.join(output_dir, "col_indices.bin"), "wb")
        mu_f = open(os.path.join(output_dir, "mu_data.bin"), "wb")
        h_f = open(os.path.join(output_dir, "h_data.bin"), "wb")
    else:
        col_idx_parts = []
        mu_parts = []
        h_parts = []

    t0 = time.time()
    mrc = mrcfile.mmap(str(mrcs_path), mode="r")
    try:
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            bs = end - start

            # Stream images from disk (memory-mapped read)
            if mrcs_indices is not None:
                batch_global = mrcs_indices[start:end]
                images = np.array(mrc.data[batch_global], dtype=np.float32)
            else:
                images = np.array(mrc.data[start:end], dtype=np.float32)
            # Corner noise estimation: measure noise from pixels outside the particle
            if estimate_corner_noise:
                corner_noise_sum, corner_noise_count = _corner_noise_accum(
                    images, box_size, corner_radius, corner_noise_sum, corner_noise_count
                )

            images_ft = fft_images(images)
            del images

            ctf_batch = compute_ctf_array_batch(ctf_params[start:end], (box_size, box_size), pixel_size)
            rot_batch = rotations[start:end]

            # GPU: residuals + extraction
            residuals_jax = compute_residuals_batch(
                images_ft, mean_ft, rot_batch, ctf_batch, return_jax=True
            )
            ctf_jax = jnp.array(ctf_batch)
            r_ctf = jnp.conj(ctf_jax) * residuals_jax
            ctf2 = jnp.abs(ctf_jax) ** 2
            rot_jax = jnp.array(rot_batch, dtype=jnp.float32)

            # GPU: Lanczos extract + perpendicular weight
            r_vals, h_vals, dp = _extract_batch(r_ctf, ctf2, rot_jax, target_norms_jax)
            w = jnp.maximum(0.0, 1.0 - dp / pw_norm_jax)
            mu = w * r_vals
            hh = w * h_vals

            # Transfer to CPU and cast to the on-disk dtypes.
            # JAX_ENABLE_X64=1 makes `mu` come back as complex128 and
            # `hh`/`w` as float64, but the on-disk layout (see
            # disk_stream memmap below) assumes complex64/float32.
            # Without the explicit cast, `tobytes()` writes 2× the
            # expected bytes, which then memmap-reads as alternating
            # valid-complex64 / real-garbage entries — manifesting as
            # ~50% corrupted real parts downstream.
            mu_np = np.asarray(mu, dtype=np.complex64).copy()
            hh_np = np.asarray(hh, dtype=np.float32).copy()
            w_np = np.asarray(w, dtype=np.float32).copy()

            for i in range(bs):
                nz = np.nonzero(w_np[i] > 0)[0]
                nz_i32 = nz.astype(np.int32)
                mu_nz = mu_np[i, nz]
                h_nz = hh_np[i, nz]
                if disk_stream:
                    col_f.write(nz_i32.tobytes())
                    mu_f.write(mu_nz.tobytes())
                    h_f.write(h_nz.tobytes())
                else:
                    col_idx_parts.append(nz_i32)
                    mu_parts.append(mu_nz)
                    h_parts.append(h_nz)
                offsets_list.append(offsets_list[-1] + len(nz))

            if end % 20000 == 0:
                print(f"    extract: {end}/{n_total}", flush=True)
    finally:
        mrc.close()
        if disk_stream:
            col_f.close()
            mu_f.close()
            h_f.close()

    t_extract = time.time() - t0

    offsets = np.array(offsets_list, dtype=np.int64)
    total_nnz = int(offsets[-1])
    total_possible = n_total * M
    density = total_nnz / total_possible
    avg_nnz = total_nnz / n_total

    if disk_stream:
        # Memory-map the binary files written during extraction
        col_indices = np.memmap(
            os.path.join(output_dir, "col_indices.bin"), dtype=np.int32, mode="r", shape=(total_nnz,)
        )
        mu_data = np.memmap(
            os.path.join(output_dir, "mu_data.bin"), dtype=np.complex64, mode="r", shape=(total_nnz,)
        )
        h_data = np.memmap(
            os.path.join(output_dir, "h_data.bin"), dtype=np.float32, mode="r", shape=(total_nnz,)
        )

        # Save offsets as .npy (small, always in memory)
        np.save(os.path.join(output_dir, "offsets.npy"), offsets)
    else:
        # Original path: concatenate in memory
        col_indices = np.concatenate(col_idx_parts).astype(np.int32)
        mu_data = np.concatenate(mu_parts).astype(np.complex64)
        h_data = np.concatenate(h_parts).astype(np.float32)

    # Corner noise variance (mean of corner pixel²)
    corner_noise_variance = None
    if estimate_corner_noise and corner_noise_count > 0:
        corner_noise_variance = float(corner_noise_sum / corner_noise_count)

    sparse_MB = (offsets.nbytes + total_nnz * (4 + 8 + 4)) / 1e6
    stats = {
        "n_images": n_total,
        "M": M,
        "total_nnz": total_nnz,
        "density": density,
        "avg_nnz_per_image": avg_nnz,
        "extract_time_s": t_extract,
        "sparse_MB": sparse_MB,
        "dense_MB": n_total * M * 12 / 1e6,
        "corner_noise_variance": corner_noise_variance,
        "perpendicular_half_width_voxels": float(perpendicular_half_width_voxels),
        "residualized_mean_map": bool(residualized_mean_map),
        "residual_mean_scale": float(residual_mean_scale),
    }

    if disk_stream:
        np.savez(os.path.join(output_dir, "stats.npz"), **{k: v for k, v in stats.items()})
    elif output_dir:
        save_sparse_extraction(
            {
                "offsets": offsets,
                "col_indices": col_indices,
                "mu_data": mu_data,
                "h_data": h_data,
                "stats": stats,
            },
            output_dir,
        )

    return {
        "offsets": offsets,
        "col_indices": col_indices,
        "mu_data": mu_data,
        "h_data": h_data,
        "stats": stats,
    }


def compute_frequency_mean(extraction, image_indices=None):
    """Estimate the per-frequency mean from raw Fourier extractions.

    Given a sparse extraction produced with zero mean (so mu_data contains
    raw CTF-weighted Fourier values rather than residuals), compute the
    weighted average at each target frequency:

        μ̂(m) = Σ_i mu_i(m) / Σ_i h_i(m)

    Parameters
    ----------
    extraction : dict
        Output from sparse_extract() with zero mean. Keys: offsets,
        col_indices, mu_data, h_data.
    image_indices : np.ndarray, optional
        Subset of image indices to use (for half-set estimation).
        If None, uses all images.

    Returns
    -------
    mu_hat : np.ndarray
        (M,) complex128 per-frequency mean estimate.
    """
    offsets = extraction["offsets"]
    col_indices = extraction["col_indices"]
    mu_data = extraction["mu_data"]
    h_data = extraction["h_data"]

    M = int(col_indices.max()) + 1 if len(col_indices) > 0 else 0
    mean_num = np.zeros(M, dtype=np.complex128)
    mean_den = np.zeros(M, dtype=np.float64)

    if image_indices is None:
        n_images = len(offsets) - 1
        image_indices = range(n_images)

    for i in image_indices:
        s, e = int(offsets[i]), int(offsets[i + 1])
        if s == e:
            continue
        cols = col_indices[s:e]
        mean_num[cols] += mu_data[s:e].astype(np.complex128)
        mean_den[cols] += h_data[s:e].astype(np.float64)

    return mean_num / np.maximum(mean_den, 1e-10)


def save_sparse_extraction(extraction: Dict, directory: str) -> None:
    """Save sparse CSR extraction to disk.

    Parameters
    ----------
    extraction : dict
        Output from sparse_extract()
    directory : str or Path
        Directory to save arrays (created if needed)
    """
    os.makedirs(directory, exist_ok=True)
    np.save(os.path.join(directory, "offsets.npy"), extraction["offsets"])
    np.save(os.path.join(directory, "col_indices.npy"), extraction["col_indices"])
    np.save(os.path.join(directory, "mu_data.npy"), extraction["mu_data"])
    np.save(os.path.join(directory, "h_data.npy"), extraction["h_data"])
    if "stats" in extraction:
        np.savez(os.path.join(directory, "stats.npz"), **{k: v for k, v in extraction["stats"].items()})
