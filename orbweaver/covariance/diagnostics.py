"""CPU diagnostics for dense probe measurements; no particle data required."""

import numpy as np


RANK_THRESHOLD = 0.1


def mean_amplitudes(positions, sigma, box_size, pixel_size, target_indices, mu_hat):
    """Evaluate Gaussian probes of the measured Fourier mean in extraction coordinates."""
    pos = np.asarray(positions, dtype=np.float32)
    indices = np.asarray(target_indices)
    mean = np.asarray(mu_hat, dtype=np.complex64)
    if (pos.ndim != 2 or pos.shape[1] != 3 or not len(pos) or not np.isfinite(pos).all()
            or indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or mean.shape != indices.shape or not np.isfinite(mean).all()
            or box_size < 1 or not np.isfinite([sigma, pixel_size]).all()
            or min(sigma, pixel_size) <= 0):
        raise ValueError("Invalid probe geometry, Fourier targets or measured mean")
    axis = np.fft.fftshift(np.fft.fftfreq(box_size, pixel_size)).astype(np.float32)
    xyz = axis[np.stack(np.unravel_index(indices, (box_size,) * 3)[::-1], axis=1)]
    envelope = np.exp(-2 * np.pi**2 * sigma**2 * np.sum(xyz * xyz, axis=1))
    amplitudes = np.empty(len(pos))
    # Bound the probe-by-frequency phase and weight temporaries.
    chunk = max(1, (1 << 20) // len(xyz))
    for i in range(0, len(pos), chunk):
        phase = np.exp(np.complex64(-2j * np.pi) * (pos[i:i + chunk] @ xyz.T))
        amplitudes[i:i + chunk] = ((envelope * phase).conj() @ mean).real
    return amplitudes


def nuisance_basis(mean):
    """Scaling and additive offset, counting a collinear direction only once."""
    norm = np.linalg.norm(mean)
    constant = np.ones(len(mean)) / np.sqrt(len(mean))
    if not norm:
        return constant[:, None]
    q, r = np.linalg.qr(np.column_stack([mean / norm, constant]))
    return q[:, np.abs(r.diagonal()) > 1e-10]


def deflate(c, q):
    """Apply the same orthogonal projection on both sides; do not truncate rank."""
    left = c - q @ (q.T @ c)
    return left - (left @ q) @ q.T


def measure(full, half0, half1):
    """Signed full spectrum, half-set Pearson agreement and reproducible positive rank."""
    a, b = half0 - half0.mean(), half1 - half1.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    corr = float(np.vdot(a, b) / denom) if denom else None
    spectrum = np.linalg.eigvalsh(full)[::-1]
    w0, u0 = np.linalg.eigh(half0)
    w1, u1 = np.linalg.eigh(half1)
    p = len(full)
    limit = min(500, 3 * p // 4, np.sum(w0 > 0), np.sum(w1 > 0))
    overlap = u0[:, ::-1][:, :limit].T @ u1[:, ::-1][:, :limit]
    score = np.empty(limit)
    for r in range(1, limit + 1):
        worst = np.linalg.svd(overlap[:r, :r], compute_uv=False)[-1]
        score[r - 1] = (np.clip(worst, 0, 1)**2 - 1/p) / (1 - 1/p)
    passed = np.flatnonzero(score >= RANK_THRESHOLD)
    rank = int(passed[-1] + 1) if len(passed) else 0
    mass = np.abs(spectrum).sum()
    metrics = {
        "halfset_pearson_r": corr, "halfset_rank": rank,
        "retained_positive_rank": min(rank, int(np.sum(spectrum > 0))),
        "negative_diagonal_fraction": float(np.mean(full.diagonal() < 0)),
        "negative_spectral_mass_fraction": float(-spectrum[spectrum < 0].sum()/mass) if mass else None,
    }
    return metrics, spectrum, score
