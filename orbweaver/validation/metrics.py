"""Signed, fixed-frame comparisons on a common Cartesian grid."""

from itertools import product

import numpy as np
from scipy import fft, ndimage


def shell_grid(size):
    k = fft.fftfreq(size) * size
    return np.rint(
        np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    ).astype(int)


def fsc(a, b, shells):
    n = len(a) // 2
    fa, fb = fft.fftn(a), fft.fftn(b)

    def bins(values):
        return np.bincount(shells.ravel(), values.ravel())[:n]

    power = np.sqrt(bins(np.abs(fa) ** 2) * bins(np.abs(fb) ** 2))
    return np.divide(bins((fa * fb.conj()).real), power, out=np.full(n, np.nan), where=power > 0)


def center_xyz(density, pixel, mask=None):
    """Centroid of positive density above a robust background, in XYZ angstrom."""
    smooth = ndimage.gaussian_filter(density, 1)
    bg = np.median(smooth)
    threshold = bg + 3 * 1.4826 * np.median(np.abs(smooth - bg))
    mass = np.maximum(smooth - threshold, 0)
    if mask is not None:
        mass *= mask
    if mass.sum() <= 0:
        return None
    return (np.array(ndimage.center_of_mass(mass))[::-1] * pixel).tolist()


def com_difference(first, second):
    if first is None or second is None:
        return None
    return float(np.linalg.norm(np.subtract(first, second)))


def model_grid(path, size, pixel):
    """Occupancy/Z-weighted heavy-atom proxy for a coarse frame check, not refinement."""
    import gemmi

    structure = gemmi.read_structure(str(path))
    if len(structure) != 1:
        raise ValueError("Supply one fitted atomic model")
    atoms = [
        a
        for chain in structure[0]
        for residue in chain
        for a in residue
        if not a.element.is_hydrogen and a.occ > 0 and a.element.atomic_number > 0
    ]
    if not atoms:
        raise ValueError("Model has no occupied heavy atoms")
    coords = np.array([list(a.pos) for a in atoms])[:, ::-1] / pixel
    weights = np.array([a.occ * a.element.atomic_number for a in atoms])
    if not np.isfinite(coords).all() or not np.isfinite(weights).all():
        raise ValueError("Nonfinite model coordinates or occupancies")
    inside = np.all((coords >= 0) & (coords < size), axis=1)
    density = np.zeros((size,) * 3, dtype=float)
    base = np.floor(coords[inside]).astype(int)
    frac = coords[inside] - base
    for shift in product((0, 1), repeat=3):
        ijk = base + shift
        valid = np.all(ijk < size, axis=1)
        fill = weights[inside] * np.prod(np.where(shift, frac, 1 - frac), axis=1)
        np.add.at(density, tuple(ijk[valid].T), fill[valid])
    dist = ndimage.distance_transform_edt(density == 0) * pixel
    mask = (1 + np.cos(np.pi * np.clip((dist - 5) / 6, 0, 1))) / 2
    proxy = ndimage.gaussian_filter(density, max(0.6, 2 / pixel), mode="constant")
    return proxy, mask, int(np.sum(~inside)), len(atoms)
