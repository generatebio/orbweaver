"""Serialize raw measurements and publish a standalone, CPU-only covariance report."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def write_probe_covariances(directory, full, half0, half1, **geometry):
    """Write the lossless raw estimator outputs to an existing staging directory."""
    directory = Path(directory)
    np.savez(directory / "probe_covariance.npz", C_probe=full, **geometry)
    np.save(directory / "C_half0.npy", half0)
    np.save(directory / "C_half1.npy", half1)


def focus_covariances(source, output, model, *, chains=None, distance=3.):
    """Select the same rows/columns from three raw matrices, before any deflation."""
    from ..probes.geometry import ProbeGrid
    from .probes import near_model, write_geometry

    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with np.load(source / "probe_covariance.npz", allow_pickle=False) as z:
        positions = z["positions"]
        box, px, sigma = int(z["box_size"]), float(z["pixel_size"]), float(z["sigma"])
        origin = z["origin"] if "origin" in z else np.zeros(3)
        center = origin + box*px/2
        keep = near_model(positions.astype(float) + center, model, chains, distance)
        idx = np.flatnonzero(keep)
        count = int(keep[:int(z["n_molecular"])].sum())
        if not count:
            raise ValueError("Focus selection retained no molecular probes; check model frame")
        grid = ProbeGrid(positions[idx], sigma, box, px, count)
        selection = np.ix_(idx, idx)
        full = z["C_probe"][selection]
        targets, mean = z["target_indices"], z["mu_hat"]
    halves = [np.load(source/f"C_half{i}.npy", mmap_mode="r", allow_pickle=False)[selection]
              for i in range(2)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".ow-focus-") as tmp:
        dest = Path(tmp)/"focus"
        dest.mkdir()
        write_geometry(dest, grid, center)
        write_probe_covariances(dest, full, *halves, positions=grid.positions,
                                n_molecular=count, sigma=sigma, box_size=box, pixel_size=px,
                                origin=origin, target_indices=targets, mu_hat=mean,
                                source_probe_indices=idx)
        dest.rename(output)


def write_covariance_report(source, output):
    """Analyze saved raw matrices, writing deflated matrices and QC to a new directory."""
    from ..covariance.diagnostics import (
        RANK_THRESHOLD, deflate, mean_amplitudes, measure, nuisance_basis,
    )
    from .covariance_plots import render
    from threadpoolctl import threadpool_limits

    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with np.load(source / "probe_covariance.npz", allow_pickle=False) as z:
        positions = z["positions"]
        n_molecular = int(z["n_molecular"])
        args = (positions, float(z["sigma"]), int(z["box_size"]), float(z["pixel_size"]),
                z["target_indices"], z["mu_hat"])
        full = z["C_probe"]
    raw = (full, *(np.load(source / f"C_half{i}.npy", allow_pickle=False) for i in range(2)))
    p = len(positions)
    if not 0 <= n_molecular <= p or any(
        c.shape != (p, p) or c.dtype.kind != "f" or not np.isfinite(c).all() for c in raw
    ):
        raise ValueError("Expected three finite real covariance matrices in saved probe order")
    # Small overlap SVDs dominate this report; a large BLAS pool is counterproductive.
    with threadpool_limits(limits=1, user_api="blas"):
        amplitudes = mean_amplitudes(*args)
        q = nuisance_basis(amplitudes)
        projected = tuple(deflate(c, q) for c in raw)
        stats = dict(probes=p, molecular_probes=n_molecular, nuisance_rank=q.shape[1],
                     rank_threshold=RANK_THRESHOLD)
        curves = {}
        for name, matrices in (("raw", raw), ("deflated", projected)):
            stats[name], curves[name + "_spectrum"], curves[name + "_overlap"] = measure(*matrices)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".ow-report-") as tmp:
        dest = Path(tmp) / "qc"
        dest.mkdir()
        np.savez(dest / "deflated_matrices.npz", C_probe=projected[0], C_half0=projected[1],
                 C_half1=projected[2], positions=positions, n_molecular=n_molecular,
                 nuisance_basis=q, mean_probe_amplitudes=amplitudes)
        np.savez(dest / "diagnostics.npz", **curves)
        render(dest, raw, projected, stats, curves)
        (dest / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
        dest.rename(output)
    return stats
