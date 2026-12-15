"""Cartesian elastic-network prior for protein C-alpha sites."""

import numpy as np
from scipy.linalg import eigh
from scipy.spatial import cKDTree


def prior_factor(xyz, cutoff=15.):
    """Return E diag(gamma^-1/2), dropping Hessian eigenvalues <= 1e-6."""
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("ANM cutoff must be positive and finite")
    n = len(xyz)
    pairs = cKDTree(xyz).query_pairs(cutoff, output_type="ndarray")
    if not len(pairs):
        raise ValueError("No ANM contacts; check model coordinates and cutoff")
    i, j = pairs.T
    delta = xyz[j] - xyz[i]
    d2 = np.sum(delta**2, axis=1)
    if np.any(d2 == 0):
        raise ValueError("Coincident C-alpha sites in the fitted model")
    springs = delta[:, :, None] * delta[:, None, :] / d2[:, None, None]
    h = np.zeros((n, 3, n, 3))
    h[i, :, j, :] = h[j, :, i, :] = -springs
    diagonal = np.zeros((n, 3, 3))
    np.add.at(diagonal, i, springs)
    np.add.at(diagonal, j, springs)
    h[np.arange(n), :, np.arange(n), :] = diagonal
    values, vectors = eigh(h.reshape(3*n, 3*n), overwrite_a=True)
    keep = values > 1e-6
    if not keep.any():
        raise ValueError("No internal ANM modes")
    return vectors[:, keep] / np.sqrt(values[keep])
