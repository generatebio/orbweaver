"""Probe centers, widths and placement in the molecular coordinate frame."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class ProbeGrid:
    positions: np.ndarray  # XYZ, angstroms relative to the physical box center
    sigma: float
    volume_size: int
    pixel_size: float
    n_molecular: int

    @property
    def n_probes(self):
        return len(self.positions)

    @classmethod
    def read(cls, path, box, pixel_size):
        with np.load(path, allow_pickle=False) as data:
            positions = data["positions"]
            sigma = float(data["sigma"].item())
            if box != data["box_size"].item() or not np.isclose(
                pixel_size, data["pixel_size"].item(), rtol=1e-6
            ):
                raise ValueError("Probe and particle Fourier grids must match")
            count = data["n_molecular"].item()
        if (positions.ndim != 2 or positions.shape[1] != 3 or not len(positions)
                or not np.isfinite(positions).all()):
            raise ValueError("Expected finite nonempty (P, 3) probe positions")
        if not np.isfinite(sigma) or sigma <= 0 or type(count) is not int or not 0 <= count <= len(positions):
            raise ValueError("Invalid Gaussian width or molecular probe count")
        return cls(positions, sigma, box, pixel_size, count)


def _tight_mask(volume, pixel_size, lowpass):
    n = len(volume)
    freq2 = np.fft.fftfreq(n, pixel_size)**2
    radial2 = freq2[:, None, None] + freq2[None, :, None] + freq2[None, None, :n//2+1]
    filtered = np.fft.irfftn(
        np.fft.rfftn(volume) * np.exp(-radial2 * (3 * lowpass)**2 / 2),
        s=volume.shape, axes=(0, 1, 2),
    ).astype(np.float32)
    if filtered.min() == filtered.max():
        raise ValueError("Constant map: cannot identify a molecular envelope")
    # 256-bin Otsu threshold; accumulate as float32 as for the reference float map.
    hist, edges = np.histogram(filtered, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    counts = hist.astype(np.float32)
    w1, w2 = np.cumsum(counts), np.cumsum(counts[::-1])[::-1]
    m1 = np.cumsum(counts * centers) / w1
    m2 = np.cumsum((counts * centers)[::-1])[::-1] / w2
    threshold = centers[np.argmax(w1[:-1] * w2[1:] * (m1[:-1] - m2[1:])**2)]
    labels, _ = ndimage.label(filtered > threshold)
    sizes = np.bincount(labels.ravel())
    if len(sizes) < 2:
        raise ValueError("No molecular density above the mask threshold")
    core = ndimage.binary_fill_holes(labels == (1 + sizes[1:].argmax()))
    z, y, x = np.ogrid[-2:3, -2:3, -2:3]
    return ndimage.binary_dilation(core, structure=z*z + y*y + x*x <= 4)


def probes_from_map(volume, pixel_size, *, sigma=7., grid_spacing=7., lowpass=8.,
                    include_solvent=False, shell_inner=3., shell_outer=8.):
    """Sample a box-anchored grid inside the tight map mask, optionally its outer shell."""
    v = np.asarray(volume)
    if v.ndim != 3 or len(set(v.shape)) != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("Expected a finite nonempty cubic ZYX map")
    lengths = (pixel_size, sigma, grid_spacing, lowpass, shell_inner, shell_outer)
    if (not np.isfinite(lengths).all() or min(lengths[:4]) <= 0 or grid_spacing < pixel_size
            or type(include_solvent) is not bool or not 0 <= shell_inner < shell_outer):
        raise ValueError("Invalid probe settings: use positive lengths, spacing >= voxel size, "
                         "and 0 <= shell_inner < shell_outer")
    mask = _tight_mask(v, pixel_size, lowpass)
    axis = np.arange(0, len(v), grid_spacing / pixel_size)
    nearest = np.clip(np.rint(axis).astype(int), 0, len(v) - 1)
    index = np.ix_(nearest, nearest, nearest)
    inside = mask[index]

    def coordinates(selected):
        z, y, x = np.nonzero(selected)
        return ((axis[np.column_stack((x, y, z))] - len(v)/2) * pixel_size).astype(np.float32)

    pos = coordinates(inside)
    count = len(pos)
    if not count:
        raise ValueError("No probes inside the molecular envelope; inspect map and grid spacing")
    if include_solvent:
        distance = ndimage.distance_transform_edt(~mask)[index] * pixel_size
        shell = ~inside & (distance >= shell_inner) & (distance <= shell_outer)
        pos = np.vstack((pos, coordinates(shell)))
    return ProbeGrid(pos, sigma, len(v), pixel_size, count)
