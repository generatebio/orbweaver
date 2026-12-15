"""Fit the manuscript C-alpha ensemble from a raw probe-covariance checkpoint."""

from pathlib import Path
from time import perf_counter

import numpy as np

from ..covariance.diagnostics import deflate, mean_amplitudes, nuisance_basis
from ..io.ensemble import publish, read_ca
from ..probes.forward import ca_forward
from .prior import prior_factor
from .solver import solve, symmetric


def _measurements(source):
    with np.load(source / "probe_covariance.npz", allow_pickle=False) as z:
        pos = z["positions"].astype(float)
        sigma, pixel, box = float(z["sigma"]), float(z["pixel_size"]), int(z["box_size"])
        n_mol, full = int(z["n_molecular"]), z["C_probe"]
        targets, mean = z["target_indices"], z["mu_hat"]
        origin = z["origin"] if "origin" in z else np.zeros(3)
    if origin.shape != (3,) or not np.isfinite(origin).all() or not 0 < n_mol <= len(pos):
        raise ValueError("Invalid probe origin or molecular probe count")
    halves = [np.load(source / f"C_half{i}.npy", allow_pickle=False) for i in range(2)]
    if any(c.shape != (len(pos), len(pos)) or c.dtype.kind != "f" or not np.isfinite(c).all()
           for c in [full, *halves]):
        raise ValueError("Expected full and half-set finite real probe covariance matrices")
    args = pos, sigma, box, pixel, targets
    a = mean_amplitudes(*args, mean)
    basis = nuisance_basis(a)
    norm2 = a @ a
    if norm2 <= 0:
        raise ValueError("No mean probe amplitude for scale calibration")
    multiplier = 1 + (basis[:, 0] @ full @ basis[:, 0]) / norm2
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Invalid mean-amplitude dilution correction; inspect covariance QC")
    # Correct the Fourier mean before evaluating the Gaussian probes, as in the reference.
    observed = mean_amplitudes(*args, mean * multiplier)
    matrices = [symmetric(deflate(full, basis))]
    for half in halves:
        # Manuscript half-set eigensystems used eigh's lower triangle before projection.
        half = np.tril(half) + np.tril(half, -1).T
        matrices.append(symmetric(deflate(half, basis)))
    return pos, sigma, n_mol, origin + box*pixel/2, observed, basis, matrices, float(multiplier)


def infer_ensemble(source, model, output, *, cutoff=15.):
    """Write the fitted mean, atom keys, Cartesian prior/posterior, and numerical diagnostics."""
    from threadpoolctl import threadpool_limits

    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    start = perf_counter()
    mean, keys = read_ca(model)
    with threadpool_limits(limits=2, user_api="blas"):
        pos, sigma, n_mol, center, observed, basis, matrices, multiplier = _measurements(source)
        xyz = mean - center
        model_a, jac = ca_forward(xyz, pos, sigma)
        model_a = model_a[:n_mol]
        keep = np.abs(model_a) > np.percentile(np.abs(model_a), 10)
        if not keep.any():
            raise ValueError("No molecular probes for calibration; inspect probe/model frame")
        eta = float(np.median(observed[:n_mol][keep] / model_a[keep]))
        if not np.isfinite(eta) or eta <= 0:
            raise ValueError("Invalid amplitude calibration; inspect map polarity and fitted model frame")
        projector = np.eye(len(pos)) - basis @ basis.T
        measurements = [symmetric(projector @ (c / eta**2) @ projector) for c in matrices]
        prep = perf_counter()
        factor = prior_factor(xyz, cutoff)
        prior_done = perf_counter()
        prior, posterior, diag = solve(factor, projector @ jac, measurements)
    report = dict(method="signed_halfset_gaussian_kl", backend="cpu", ca_sites=len(keys),
                  probes=len(pos), molecular_probes=n_mol, calibration_probes=int(keep.sum()),
                  model=str(model), source=str(source), amplitude_scale=eta,
                  mean_dilution_multiplier=multiplier, anm_cutoff_A=cutoff,
                  internal_modes=factor.shape[1], preparation_s=prep-start,
                  prior_factor_s=prior_done-prep, update_s=perf_counter()-prior_done, **diag)
    publish(output, mean, keys, prior, posterior, report)
    return report
