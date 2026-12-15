"""Tiny numerical checks: validate the toolchain without opening any particle data."""

from time import perf_counter

import numpy as np


def check_gpu():
    import jax
    import jax.numpy as jnp
    from . import gpu_pack as pack, analytic_noise_gpu as noise
    from .build import cuda_device

    start = perf_counter()
    jax.config.update("jax_enable_x64", True)
    device = cuda_device()
    pack.register_gpu_pack_targets()
    noise.register_sparse_noise_target()
    ready = perf_counter()
    offsets = np.array([0, 2, 4], dtype=np.int64)
    columns = np.array([0, 3, 1, 2], dtype=np.int32)
    mu = np.array([1 + 2j, 3 - 1j, -2 + 4j, 7 + 0j], dtype=np.complex64)
    h = np.array([0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    lut = np.full(pack.K_TOTAL_BLOCKS, -1, dtype=np.int16)
    lut[:2] = [0, 1]
    mask = np.array([True, False])
    args = (offsets, columns, mu, h, lut)
    plain = pack.gpu_pack(*args, A=2, block_size=2)
    reference = pack.pack_csr_to_blocks_reference(*args, A=2, block_size=2)
    for actual, expected in zip(plain, reference):
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-7, rtol=1e-6)
    dual = pack.gpu_pack_masked_dual(*args, mask, A=2, block_size=2)
    ref_dual = pack.pack_csr_to_blocks_masked_dual_reference(*args, mask, A=2, block_size=2)
    for actual, expected in zip(dual, ref_dual):
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-7, rtol=1e-6)

    acts = np.array([[0, 1], [0, 1]], dtype=np.int32)
    fh = np.array(
        [[[1.0, 0.0, 2.0], [0.0, 3.0, 1.0]], [[2.0, 1.0, 0.0], [1.0, 0.0, 4.0]]], dtype=np.float32
    )
    fa = fh[:, :, ::-1].copy()
    weights = np.array([1.0, 0.7])
    lookup = np.array([[0]], dtype=np.int32)
    actual = np.asarray(
        noise.accumulate_sparse_footprints(
            jnp.zeros((4, 1, 2, 2), dtype=jnp.float64), acts, fh, fa, mask, weights, lookup
        )
    )
    expected = np.zeros((4, 1, 2, 2))
    for i in range(2):
        hh = weights[i] * fh[i].astype(float) @ fh[i].astype(float).T
        ha = weights[i] * fh[i].astype(float) @ fa[i].astype(float).T
        expected[0, 0] += hh
        expected[1, 0] += ha
        if mask[i]:
            expected[2, 0] += hh
            expected[3, 0] += ha
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    return dict(
        device=device.device_kind,
        architecture=device.compute_capability,
        build_and_load_s=ready - start,
        numerical_checks_s=perf_counter() - ready,
    )
