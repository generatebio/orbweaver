from functools import partial

import numpy as np

import jax.numpy as jnp
from jax import jit, vmap


def _trilinear_interp_complex(volume: jnp.ndarray, coords: jnp.ndarray) -> jnp.ndarray:
    """
    Trilinear interpolation for complex volumes.

    Parameters
    ----------
    volume : jnp.ndarray
        (N, N, N) complex 3D volume
    coords : jnp.ndarray
        (3, ...) coordinates in array index space [0, N)

    Returns
    -------
    values : jnp.ndarray
        Interpolated complex values
    """
    N = volume.shape[0]

    # Flatten for vectorized processing
    original_shape = coords.shape[1:]
    coords_flat = coords.reshape(3, -1)

    # Clip to valid range
    coords_clipped = jnp.clip(coords_flat, 0, N - 1.001)

    # Integer and fractional parts
    i0 = coords_clipped.astype(jnp.int32)
    frac = coords_clipped - i0
    i1 = jnp.minimum(i0 + 1, N - 1)

    # Extract weights
    dz, dy, dx = frac[0], frac[1], frac[2]
    z0, y0, x0 = i0[0], i0[1], i0[2]
    z1, y1, x1 = i1[0], i1[1], i1[2]

    # 8 corner values (volume is complex)
    c000 = volume[z0, y0, x0]
    c001 = volume[z0, y0, x1]
    c010 = volume[z0, y1, x0]
    c011 = volume[z0, y1, x1]
    c100 = volume[z1, y0, x0]
    c101 = volume[z1, y0, x1]
    c110 = volume[z1, y1, x0]
    c111 = volume[z1, y1, x1]

    # Trilinear interpolation
    c00 = c000 * (1 - dx) + c001 * dx
    c01 = c010 * (1 - dx) + c011 * dx
    c10 = c100 * (1 - dx) + c101 * dx
    c11 = c110 * (1 - dx) + c111 * dx

    c0 = c00 * (1 - dy) + c01 * dy
    c1 = c10 * (1 - dy) + c11 * dy

    values = c0 * (1 - dz) + c1 * dz

    return values.reshape(original_shape)


@partial(jit, static_argnums=(2, 3))
def _extract_slice_fourier(
    volume_ft: jnp.ndarray,
    rotation: jnp.ndarray,
    image_size: int,
    volume_size: int,
) -> jnp.ndarray:
    """
    Extract a 2D Fourier slice from a 3D Fourier volume.

    Parameters
    ----------
    volume_ft : jnp.ndarray
        (N, N, N) complex Fourier volume (DC at center, fftshifted)
    rotation : jnp.ndarray
        (3, 3) rotation matrix
    image_size : int
        Size of output 2D slice
    volume_size : int
        Size of 3D volume

    Returns
    -------
    slice_2d : jnp.ndarray
        (image_size, image_size) complex Fourier slice (DC at center)
    """
    N_img = image_size
    N_vol = volume_size

    # Frequency grid for 2D slice (normalized, DC at center)
    freq = jnp.fft.fftshift(jnp.fft.fftfreq(N_img))
    fy, fx = jnp.meshgrid(freq, freq, indexing="ij")
    fz = jnp.zeros_like(fx)

    # Stack as (kx, ky, kz)
    slice_coords = jnp.stack([fx, fy, fz], axis=0)

    # Rotate to volume frame
    R_inv = rotation.T
    slice_flat = slice_coords.reshape(3, -1)
    rotated_flat = R_inv @ slice_flat
    rotated = rotated_flat.reshape(3, N_img, N_img)

    # Convert normalized coords to array indices
    # normalized [-0.5, 0.5] -> [0, N_vol) with DC at center
    coords = jnp.stack(
        [
            (rotated[2] + 0.5) * N_vol,  # kz -> axis 0
            (rotated[1] + 0.5) * N_vol,  # ky -> axis 1
            (rotated[0] + 0.5) * N_vol,  # kx -> axis 2
        ],
        axis=0,
    )

    # Interpolate
    slice_2d = _trilinear_interp_complex(volume_ft, coords)

    return slice_2d


_extract_slice_fourier_batch = (
    vmap(
        _extract_slice_fourier,
        in_axes=(None, 0, None, None),
    )
    if vmap is not None
    else None
)


def compute_residuals_batch(
    images_ft: np.ndarray,
    mean_volume_ft: np.ndarray,
    rotations: np.ndarray,
    ctf_values: np.ndarray,
    return_jax: bool = False,
):
    """
    Compute residuals for a batch of images.

    residuals[i] = images_ft[i] - ctf_values[i] × slice(mean, rotations[i])

    Parameters
    ----------
    images_ft : np.ndarray
        (K, N, N) complex image Fourier transforms (DC at center)
    mean_volume_ft : np.ndarray
        (N_vol, N_vol, N_vol) complex mean Fourier volume (DC at center)
    rotations : np.ndarray
        (K, 3, 3) rotation matrices
    ctf_values : np.ndarray
        (K, N, N) CTF values
    return_jax : bool
        If True, return JAX array directly (avoids GPU→CPU transfer).
        Default False for backward compatibility.

    Returns
    -------
    residuals : np.ndarray or jnp.ndarray
        (K, N, N) complex residuals in Fourier space.
        Returns JAX array if return_jax=True, NumPy array otherwise.
    """
    K, image_size, _ = images_ft.shape
    volume_size = mean_volume_ft.shape[0]

    # Convert to JAX arrays
    images_jax = jnp.array(images_ft)
    mean_jax = jnp.array(mean_volume_ft)
    rotations_jax = jnp.array(rotations)
    ctf_jax = jnp.array(ctf_values)

    # Batch extract slices
    if _extract_slice_fourier_batch is not None:
        mean_slices = _extract_slice_fourier_batch(mean_jax, rotations_jax, image_size, volume_size)
    else:
        # Fallback: loop
        mean_slices = jnp.stack(
            [
                _extract_slice_fourier(mean_jax, rotations_jax[i], image_size, volume_size)
                for i in range(K)
            ]
        )

    # Compute residuals
    residuals = images_jax - ctf_jax * mean_slices

    if return_jax:
        return residuals
    return np.array(residuals)


def fft_images(images: np.ndarray) -> np.ndarray:
    """
    Compute 2D FFT of images with DC at center.

    Parameters
    ----------
    images : np.ndarray
        (K, N, N) real-space images

    Returns
    -------
    images_ft : np.ndarray
        (K, N, N) complex Fourier transforms (DC at center)
    """
    # Ensure we get complex64 from float32 input (numpy defaults to complex128)
    shifted = np.fft.ifftshift(images, axes=(-2, -1))
    ft = np.fft.fft2(shifted)
    if images.dtype == np.float32:
        ft = ft.astype(np.complex64)
    return np.fft.fftshift(ft, axes=(-2, -1))


def prepare_mean_for_residuals(mean_volume: np.ndarray) -> np.ndarray:
    """
    Prepare mean volume for residual computation.

    Computes the 3D FFT with DC at center.

    Parameters
    ----------
    mean_volume : np.ndarray
        (N, N, N) real-space mean volume

    Returns
    -------
    mean_ft : np.ndarray
        (N, N, N) complex Fourier volume (DC at center)
    """
    ft = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(mean_volume)))
    if mean_volume.dtype == np.float32:
        ft = ft.astype(np.complex64)
    return ft
