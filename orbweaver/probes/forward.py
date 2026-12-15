"""Predicted probe amplitudes and their derivatives with respect to atomic positions."""

import numpy as np


def ca_forward(xyz, positions, sigma):
    """Carbon Gaussian overlap and its Cartesian derivative, on the reference CPU backend."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def amplitudes(x, r, width):
        d2 = (jnp.sum(x*x, axis=1)[:, None] + jnp.sum(r*r, axis=1)[None, :]
              - 2 * (x @ r.T))
        return (6 * jnp.exp(-d2 / (2 * width**2))).sum(axis=0)

    center = xyz.mean(axis=0)
    with jax.default_device(jax.devices("cpu")[0]):
        x = jnp.asarray(xyz-center, dtype=jnp.float32)
        r = jnp.asarray(positions-center, dtype=jnp.float32)
        delta = x[None, :, :] - r[:, None, :]
        weights = jnp.exp(-jnp.sum(delta**2, axis=-1)/(2*sigma**2))
        jac = (-6 / sigma**2 * weights[:, :, None] * delta).reshape(len(r), -1)
        return np.asarray(amplitudes(x, r, sigma)), np.asarray(jac)
