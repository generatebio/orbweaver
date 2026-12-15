"""CUDA FFI wrapper for sparse analytic-noise footprint accumulation."""

from __future__ import annotations

import ctypes
import functools
import pathlib
from typing import Any

import jax
import jax.numpy as jnp

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_DEFAULT_SOURCE = _THIS_DIR / "analytic_noise_gpu.cu"
_DEFAULT_LIBRARY = _THIS_DIR / "libanalytic_noise_gpu.so"
_TARGET = "orbweaver_accumulate_sparse_noise_footprints"

_SHARED_LIBRARY: ctypes.CDLL | None = None
_REGISTERED = False


def register_sparse_noise_target() -> None:
    """Compile if needed, then register the analytical noise operation."""
    global _SHARED_LIBRARY, _REGISTERED
    if _REGISTERED:
        return
    from .build import kernel_library

    library_path = kernel_library(_DEFAULT_SOURCE)
    _SHARED_LIBRARY = ctypes.cdll.LoadLibrary(str(library_path))
    jax.ffi.register_ffi_target(
        _TARGET,
        jax.ffi.pycapsule(_SHARED_LIBRARY.AccumulateSparseFootprints),
        platform="CUDA",
    )
    _REGISTERED = True


@functools.lru_cache(maxsize=None)
def _sparse_call(
    n_images: int,
    cap: int,
    n_pixels: int,
    n_pairs: int,
    block_size: int,
    n_blocks: int,
) -> Any:
    register_sparse_noise_target()
    output = jax.ShapeDtypeStruct((4, n_pairs, block_size, block_size), jnp.float64)
    call = jax.ffi.ffi_call(
        _TARGET,
        output,
        input_layouts=[
            (0, 1, 2, 3),
            (0, 1),
            (0, 1, 2),
            (0, 1, 2),
            (0,),
            (0,),
            (0, 1),
        ],
        output_layouts=(0, 1, 2, 3),
        input_output_aliases={0: 0},
    )
    return jax.jit(call, backend="gpu", donate_argnums=(0,))


def accumulate_sparse_footprints(
    accum,
    acts,
    footprints_h,
    footprints_a,
    half0,
    particle_weights,
    pair_lookup,
):
    """Accumulate one footprint batch into packed full/half noise blocks."""
    if not jax.config.x64_enabled:
        raise RuntimeError("sparse analytic-noise accumulation requires JAX_ENABLE_X64=1")
    accum = jnp.asarray(accum, dtype=jnp.float64)
    acts = jnp.asarray(acts, dtype=jnp.int32)
    footprints_h = jnp.asarray(footprints_h, dtype=jnp.float32)
    footprints_a = jnp.asarray(footprints_a, dtype=jnp.float32)
    half0 = jnp.asarray(half0, dtype=jnp.bool_)
    particle_weights = jnp.asarray(particle_weights, dtype=jnp.float64)
    pair_lookup = jnp.asarray(pair_lookup, dtype=jnp.int32)
    n_images, cap = acts.shape
    n_pixels = footprints_h.shape[2]
    _, n_pairs, block_size, _ = accum.shape
    n_blocks = pair_lookup.shape[0]
    return _sparse_call(n_images, cap, n_pixels, n_pairs, block_size, n_blocks)(
        accum,
        acts,
        footprints_h,
        footprints_a,
        half0,
        particle_weights,
        pair_lookup,
    )
