import numpy as np


def vec_indices_to_vol_coords_batch(
    flat_indices: np.ndarray,
    volume_size: int,
) -> np.ndarray:
    """
    Convert multiple flat indices to 3D coordinates.

    Parameters
    ----------
    flat_indices : np.ndarray
        (n,) flat indices
    volume_size : int
        Size N

    Returns
    -------
    coords : np.ndarray
        (n, 3) coordinates
    """
    N = volume_size
    kz = flat_indices // (N * N)
    remainder = flat_indices % (N * N)
    ky = remainder // N
    kx = remainder % N
    return np.stack([kz, ky, kx], axis=-1).astype(np.float32)
