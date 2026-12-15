"""Fixed-strength Gaussian KL update, following the manuscript soft-constraint fit."""

import numpy as np
from scipy.linalg import eigh


def symmetric(a):
    return (a + a.T) * .5


def solve(factor, jacobian, observations):
    """Update the observable prior subspace; preserve its unobservable complement."""
    full, half0, half1 = observations
    prior = factor @ factor.T
    delta = (half0-half1)/2
    row_var = np.mean(delta**2, axis=1)
    noise = row_var.mean()
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError("Cannot estimate measurement uncertainty from identical or invalid halves")
    white = (.9 * row_var/noise + .1)**(-.5)
    forward = (jacobian @ factor) * white[:, None]
    q, u = eigh(symmetric(forward @ forward.T))
    keep = q > q[-1]*1e-8
    if q[-1] <= 0 or not keep.any():
        raise ValueError("The probes do not constrain any internal ANM directions")
    q, u = q[keep], u[:, keep]
    project = u.T * white
    projected_delta = project @ delta @ project.T
    variance = np.sum(projected_delta**2) / (len(q)*(len(q)+1))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("No measurable half-set uncertainty in the observable directions")
    # Positive root of the soft-constraint quadratic, using the stable branch for
    # negative observations. Negative measured eigenvalues are not clipped.
    obs = symmetric(project @ full @ project.T)
    s, v = eigh(obs - np.diag(variance/q))
    root = np.hypot(s, 2*np.sqrt(variance))
    fit = np.empty_like(s)
    pos = s >= 0
    fit[pos] = (s[pos] + root[pos])/2
    fit[~pos] = 2*variance/(root[~pos]-s[~pos])
    update = symmetric((v * fit) @ v.T) - np.diag(q)
    lift = (factor @ (forward.T @ u)) / q
    posterior = symmetric(prior + lift @ update @ lift.T)
    if not np.isfinite(posterior).all():
        raise ValueError("Nonfinite inferred covariance")
    return prior, posterior, {"halfset_noise_variance": float(variance),
                              "observable_dimension": len(q)}
