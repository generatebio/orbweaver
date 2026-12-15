"""Without missing frequencies the estimator must recover direct real-space probe moments."""

import numpy as np


def test_contraction_matches_direct_probe_samples_for_both_halves():
    import jax.numpy as jnp
    from orbweaver.covariance.blockwise import _download_normalize_contract

    rng = np.random.default_rng(18)

    def complex_samples(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype("complex64")

    y, w = complex_samples((12, 4)), complex_samples((3, 4))
    y -= y.mean(axis=0)
    halves = np.arange(len(y)) % 2
    ranges = [(0, 2), (2, 4)]
    pairs = [(0, 0), (0, 1), (1, 1)]

    def blocks(a):
        return {(s, t): jnp.asarray(a[s * 2 : s * 2 + 2, t * 2 : t * 2 + 2]) for s, t in pairs}

    accumulators = []
    for data in (y, y[halves == 0]):
        for moment in (data.T @ data.conj(), data.T @ data, np.full((4, 4), len(data))):
            accumulators.append(blocks(moment))
    results = [np.zeros((3, 3)) for _ in range(3)]
    _download_normalize_contract(*accumulators, pairs, ranges, w, None, *results, verbose=False)
    for data, measured in zip((y, y[halves == 0], y[halves == 1]), results):
        samples = np.real(data @ w.conj().T)
        np.testing.assert_allclose(measured, samples.T @ samples / len(data), rtol=2e-5, atol=2e-6)
