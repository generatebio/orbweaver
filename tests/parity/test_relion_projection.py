"""Test native RELION poses and origin signs against relion_project (no CTF/no noise)."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from orbweaver.io import read_relion


def _centered_fft(a):
    from scipy.fft import fftn, fftshift, ifftshift

    return fftshift(fftn(ifftshift(a)))


def _oversampled_low_band(volume):
    """Keep low map frequencies, then oversample for independent Fourier slices."""
    from scipy.fft import fftshift, ifftn, ifftshift

    c = len(volume) // 2
    cut = slice(c - 48, c + 48)
    spectrum = _centered_fft(volume)[cut, cut, cut].copy()
    small = fftshift(ifftn(ifftshift(spectrum))).real
    return _centered_fft(np.pad(small, 48))


def _project_fourier(grid, rotation, kxy):
    from scipy.ndimage import map_coordinates

    xyz = rotation.T @ np.vstack((kxy, np.zeros(kxy.shape[1])))
    coords = len(grid) // 2 + 2 * xyz[::-1]
    return map_coordinates(grid, coords, order=1, prefilter=False)


def _score(x, y):
    return float(np.vdot(x, y).real / (np.linalg.norm(x) * np.linalg.norm(y)))


def test_native_relion_projections(tmp_path):
    keys = ["ORBWEAVER_NATIVE_STAR", "ORBWEAVER_NATIVE_MAP", "ORBWEAVER_RELION_PROJECT"]
    if not any(os.getenv(k) for k in keys):
        pytest.skip("set native RELION STAR, map and relion_project executable")
    assert all(os.getenv(k) for k in keys), "incomplete native RELION fixture"
    import mrcfile
    import starfile

    src, volume = [Path(os.environ[k]).resolve() for k in keys[:2]]
    exe = os.environ[keys[2]]  # Some installations dispatch by executable basename.
    blocks = starfile.read(src, always_dict=True)
    blocks["particles"] = blocks["particles"].iloc[[0, 1, 2, 7]].copy()
    subset = tmp_path / "refined-subset.star"
    starfile.write(blocks, subset, float_format="%.10g")
    table = read_relion(subset, project_root=src.parent, image_sign=1)
    # These are projections, not experimental pixels. No CTF or sign
    # correction: isolate orientation, origin and Fourier grid conventions.
    subprocess.run(
        [
            exe,
            "--i",
            volume,
            "--ang",
            subset,
            "--o",
            tmp_path / "views",
            "--angpix",
            str(table.pixel_size),
            "--maxres",
            "8",
        ],
        cwd=tmp_path,
        check=True,
        timeout=180,
    )
    with mrcfile.mmap(volume) as m:
        grid = _oversampled_low_band(m.data)
    with mrcfile.mmap(tmp_path / "views.mrcs") as m:
        images = m.data.copy()
    n = table.box
    assert images.shape == (4, n, n)
    y, x = np.mgrid[-24:25, -24:25]
    band = (x * x + y * y >= 16) & (x * x + y * y <= 24**2)
    kxy = np.stack((x[band], y[band]))
    scores = []
    for i, (r, shift) in enumerate(zip(table.rotations, table.shifts_A / table.pixel_size)):
        observed = _centered_fft(images[i])[n // 2 + kxy[1], n // 2 + kxy[0]]
        # rlnOrigin translates an observation into its centered reference.
        center = np.exp(-2j * np.pi * (shift @ kxy) / n)
        pred = _project_fourier(grid, r, kxy)
        scores.append(
            [
                _score(observed * center, pred),
                _score(observed * center, _project_fourier(grid, r.T, kxy)),
                _score(observed * center.conj(), pred),
                _score(-observed * center, pred),
            ]
        )
    scores = np.array(scores)
    print("signed projection agreement [correct, transpose, reverse shift, invert]:", scores)
    assert scores[:, 0].min() > 0.95
    assert scores[:, 0].mean() > 0.98
    assert np.all(scores[:, 0].mean() - scores[:, 1:].mean(axis=0) > 0.05)
