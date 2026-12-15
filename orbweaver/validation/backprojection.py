"""Low-resolution, CTF-weighted Fourier backprojection of independent observations."""

from itertools import product

import mrcfile
import numpy as np
from scipy import fft
from scipy.constants import c, e, h, m_e


def sample_halves(halves, count, seed):
    """Balanced sampling without replacement, preserving the refinement's split."""
    if not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError("The requested particle count must be an integer of at least two")
    rng = np.random.default_rng(seed)
    selected = []
    for half in (0, 1):
        ids = np.flatnonzero(halves == half)
        take = min(len(ids), (count + 1 - half) // 2)
        selected.append(np.sort(rng.choice(ids, take, replace=False)))
    return selected


def original_rows(work):
    if work.symmetry_mate is not None:
        rows = np.flatnonzero(work.symmetry_mate == 0)
    else:
        rows = np.arange(work.n_poses)
    if len(np.unique(work.image_indices[rows])) != work.n_images or len(rows) != work.n_images:
        raise ValueError("Cannot identify exactly one original pose per physical image")
    return rows


def image_ctf(params, row, s2, angle):
    voltage = params["voltage"][row].item() * 1000
    wavelength = h * 1e10 / np.sqrt(2 * m_e * e * voltage * (1 + e * voltage / (2 * m_e * c * c)))
    u, v = (params[k][row].item() for k in ("defocus_u", "defocus_v"))
    df = (u + v + (u - v) * np.cos(2 * (angle - np.deg2rad(params["astigmatism_angle"][row])))) / 2
    phase = np.pi * wavelength * s2 * (
        df - 0.5 * params["cs"][row] * 1e7 * wavelength**2 * s2
    ) + np.deg2rad(params["phase_shift"][row])
    w = params["amplitude_contrast"][row]
    # Same signed CTF as the covariance estimator. The stack has already
    # received its import-time polarity multiplier; never fit another here.
    return -np.sqrt(1 - w * w) * np.sin(phase) - w * np.cos(phase)


def reconstruct(work, rows_by_half, size):
    """Grid centered slices with their original R and CTF; no target map or prior."""
    fov = work.box * work.pixel_size
    center = size // 2
    y, x = np.mgrid[-center:center, -center:center]
    keep = (x * x + y * y > 0) & (x * x + y * y <= (center - 2) ** 2)
    x, y = x[keep], y[keep]
    k = np.stack((x, y, np.zeros_like(x)))
    s2 = (x * x + y * y) / fov**2
    angle = np.arctan2(y, x)
    sums, weights = [], []
    with mrcfile.mmap(work.stack, mode="r") as stack:
        images = stack.data.reshape(-1, work.box, work.box)
        for rows in rows_by_half:
            total = np.zeros(size**3, np.complex128)
            weight = np.zeros(size**3)
            for row in rows:
                image = images[work.image_indices[row]]
                if not np.isfinite(image).all():
                    raise ValueError(f"Nonfinite particle image at index {work.image_indices[row]}")
                # origin=N/2 in both real-space images and the volume; k is
                # in cycles/box so no translation or resize is applied here.
                obs = fft.fft2(fft.ifftshift(image))[y, x]
                ctf = image_ctf(work.ctf, row, s2, angle)
                coords = (work.rotations[row].T @ k)[::-1] + center
                base = np.floor(coords).astype(int)
                frac = coords - base
                signal, power = obs * ctf, ctf**2
                for offsets in product((0, 1), repeat=3):
                    d = np.array(offsets)[:, None]
                    coeff = np.prod(np.where(d, frac, 1 - frac), axis=0)
                    idx = np.ravel_multi_index(base + d, (size,) * 3)
                    np.add.at(total, idx, coeff * signal)
                    np.add.at(weight, idx, coeff * power)
            sums.append(total.reshape((size,) * 3))
            weights.append(weight.reshape((size,) * 3))

    def density(total, weight):
        ft = total / (weight + max(float(weight.max()) * 0.005, 1e-12))
        return fft.fftshift(fft.ifftn(fft.ifftshift(ft))).real.astype(np.float32)

    half = [density(s, w) for s, w in zip(sums, weights)]
    return density(sums[0] + sums[1], weights[0] + weights[1]), half, weights
