from __future__ import annotations

import ctypes
import functools
import pathlib
from dataclasses import dataclass
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_DEFAULT_SOURCE = _THIS_DIR / "gpu_pack.cu"
_DEFAULT_LIBRARY = _THIS_DIR / "libgpu_pack.so"

_PACK_TARGET = "orbweaver_pack_csr_to_blocks"
_PACK_MASKED_DUAL_TARGET = "orbweaver_pack_csr_to_blocks_masked_dual"

# Mirror of `kTotalBlocks` in gpu_pack.cu. Both sides must agree: callers must
# pad `active_lut` to shape (K_TOTAL_BLOCKS,) with trailing -1s. Bump both if
# you run configurations with T > K_TOTAL_BLOCKS.
K_TOTAL_BLOCKS = 128

_SHARED_LIB: ctypes.CDLL | None = None
_TARGETS_REGISTERED = False


@dataclass(slots=True)
class FixedNnzScratch:
    """Reusable host buffers for keeping nnz shapes static across chunks.

    JAX recompiles for new input shapes. If nnz_chunk varies from chunk to
    chunk, copy each chunk into a fixed-capacity scratch buffer and pass the
    full buffers to :func:`gpu_pack`. The kernel only reads entries up to
    ``chunk_offs[-1]``, so the padded tail is ignored.
    """

    cols: np.ndarray
    mu: np.ndarray
    h: np.ndarray

    @classmethod
    def allocate(cls, nnz_cap: int) -> "FixedNnzScratch":
        if nnz_cap <= 0:
            raise ValueError("nnz_cap must be positive")
        return cls(
            cols=np.empty((nnz_cap,), dtype=np.int32),
            mu=np.empty((nnz_cap,), dtype=np.complex64),
            h=np.empty((nnz_cap,), dtype=np.float32),
        )

    @property
    def nnz_cap(self) -> int:
        return int(self.cols.shape[0])

    def copy_from(
        self,
        chunk_cols: np.ndarray,
        chunk_mu: np.ndarray,
        chunk_h: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nnz = int(chunk_cols.shape[0])
        if nnz > self.nnz_cap:
            raise ValueError(f"chunk nnz {nnz} exceeds scratch capacity {self.nnz_cap}")
        if chunk_mu.shape != chunk_cols.shape or chunk_h.shape != chunk_cols.shape:
            raise ValueError("chunk_cols, chunk_mu, and chunk_h must have identical shapes")

        self.cols[:nnz] = np.asarray(chunk_cols, dtype=np.int32, order="C")
        self.mu[:nnz] = np.asarray(chunk_mu, dtype=np.complex64, order="C")
        self.h[:nnz] = np.asarray(chunk_h, dtype=np.float32, order="C")
        return self.cols, self.mu, self.h


def _gpu_available() -> bool:
    return any(device.platform in {"gpu", "cuda"} for device in jax.devices())


def _as_shape_tuple(shape: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(x) for x in shape)


def _as_int(value: Any, *, name: str) -> int:
    out = int(value)
    if out <= 0:
        raise ValueError(f"{name} must be positive")
    return out


def register_gpu_pack_targets() -> None:
    """Compile if needed, then register both GPU pack operations."""
    global _SHARED_LIB, _TARGETS_REGISTERED
    if _TARGETS_REGISTERED:
        return
    from .build import kernel_library

    library_path = kernel_library(_DEFAULT_SOURCE)

    _SHARED_LIB = ctypes.cdll.LoadLibrary(str(library_path))
    jax.ffi.register_ffi_target(
        _PACK_TARGET,
        jax.ffi.pycapsule(_SHARED_LIB.PackCsrToBlocks),
        platform="CUDA",
    )
    jax.ffi.register_ffi_target(
        _PACK_MASKED_DUAL_TARGET,
        jax.ffi.pycapsule(_SHARED_LIB.PackCsrToBlocksMaskedDual),
        platform="CUDA",
    )
    _TARGETS_REGISTERED = True


@functools.lru_cache(maxsize=None)
def _pack_call(
    A: int,
    N_chunk: int,
    block_size: int,
) -> Any:
    register_gpu_pack_targets()
    out_shapes = (
        jax.ShapeDtypeStruct((A, N_chunk, block_size), jnp.complex64),
        jax.ShapeDtypeStruct((A, N_chunk, block_size), jnp.float32),
    )
    call = jax.ffi.ffi_call(
        _PACK_TARGET,
        out_shapes,
        input_layouts=[None, None, None, None, None],
        output_layouts=[(0, 1, 2), (0, 1, 2)],
    )
    return jax.jit(call, backend="gpu")


@functools.lru_cache(maxsize=None)
def _pack_masked_dual_call(
    A: int,
    N_chunk: int,
    block_size: int,
) -> Any:
    register_gpu_pack_targets()
    out_shapes = (
        jax.ShapeDtypeStruct((A, N_chunk, block_size), jnp.complex64),
        jax.ShapeDtypeStruct((A, N_chunk, block_size), jnp.float32),
        jax.ShapeDtypeStruct((A, N_chunk, block_size), jnp.complex64),
        jax.ShapeDtypeStruct((A, N_chunk, block_size), jnp.float32),
    )
    call = jax.ffi.ffi_call(
        _PACK_MASKED_DUAL_TARGET,
        out_shapes,
        input_layouts=[None, None, None, None, None, None],
        output_layouts=[(0, 1, 2), (0, 1, 2), (0, 1, 2), (0, 1, 2)],
    )
    return jax.jit(call, backend="gpu")


def _normalize_base_inputs(
    chunk_offs: Any,
    chunk_cols: Any,
    chunk_mu: Any,
    chunk_h: Any,
    active_lut: Any,
    *,
    A: int,
    block_size: int,
) -> tuple[int, int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    if not _gpu_available():
        raise RuntimeError("gpu_pack requires a CUDA-enabled JAX runtime")

    A = _as_int(A, name="A")
    block_size = _as_int(block_size, name="block_size")

    chunk_offs = jnp.asarray(chunk_offs, dtype=jnp.int64)
    chunk_cols = jnp.asarray(chunk_cols, dtype=jnp.int32)
    chunk_mu = jnp.asarray(chunk_mu, dtype=jnp.complex64)
    chunk_h = jnp.asarray(chunk_h, dtype=jnp.float32)
    active_lut = jnp.asarray(active_lut, dtype=jnp.int16)

    if chunk_offs.ndim != 1:
        raise ValueError("chunk_offs must be 1D")
    if chunk_cols.ndim != 1 or chunk_mu.ndim != 1 or chunk_h.ndim != 1:
        raise ValueError("chunk_cols, chunk_mu, and chunk_h must all be 1D")
    if active_lut.shape != (K_TOTAL_BLOCKS,):
        raise ValueError(
            f"active_lut must have shape ({K_TOTAL_BLOCKS},), got {tuple(active_lut.shape)}"
        )
    if chunk_cols.shape != chunk_mu.shape or chunk_cols.shape != chunk_h.shape:
        raise ValueError("chunk_cols, chunk_mu, and chunk_h must have identical shapes")

    N_chunk = int(chunk_offs.shape[0]) - 1
    if N_chunk < 0:
        raise ValueError("chunk_offs must have length at least 1")

    return A, block_size, chunk_offs, chunk_cols, chunk_mu, chunk_h, active_lut


def gpu_pack(
    chunk_offs: Any,
    chunk_cols: Any,
    chunk_mu: Any,
    chunk_h: Any,
    active_lut: Any,
    *,
    A: int,
    block_size: int = 11_000,
) -> tuple[jax.Array, jax.Array]:
    """Scatter CSR chunk data into dense GPU block tensors.

    Notes
    -----
    ``A`` and ``block_size`` are static because they define the output shape.
    ``N_chunk`` is inferred from ``chunk_offs.shape[0] - 1``.

    For stable compilation, keep the 1D nnz arrays at a fixed shape across
    chunks by padding them to a common capacity with :class:`FixedNnzScratch`.
    The kernel only reads up to ``chunk_offs[-1]``.
    """

    A, block_size, chunk_offs, chunk_cols, chunk_mu, chunk_h, active_lut = _normalize_base_inputs(
        chunk_offs,
        chunk_cols,
        chunk_mu,
        chunk_h,
        active_lut,
        A=A,
        block_size=block_size,
    )
    N_chunk = int(chunk_offs.shape[0]) - 1
    return _pack_call(A, N_chunk, block_size)(
        chunk_offs,
        chunk_cols,
        chunk_mu,
        chunk_h,
        active_lut,
    )


def gpu_pack_masked_dual(
    chunk_offs: Any,
    chunk_cols: Any,
    chunk_mu: Any,
    chunk_h: Any,
    active_lut: Any,
    mask: Any,
    *,
    A: int,
    block_size: int = 11_000,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Scatter once into full and masked-half outputs simultaneously."""

    A, block_size, chunk_offs, chunk_cols, chunk_mu, chunk_h, active_lut = _normalize_base_inputs(
        chunk_offs,
        chunk_cols,
        chunk_mu,
        chunk_h,
        active_lut,
        A=A,
        block_size=block_size,
    )
    mask = jnp.asarray(mask, dtype=jnp.bool_)
    N_chunk = int(chunk_offs.shape[0]) - 1
    if mask.shape != (N_chunk,):
        raise ValueError(f"mask must have shape ({N_chunk},)")

    return _pack_masked_dual_call(A, N_chunk, block_size)(
        chunk_offs,
        chunk_cols,
        chunk_mu,
        chunk_h,
        active_lut,
        mask,
    )


def pack_csr_to_blocks_reference(
    chunk_offs: Any,
    chunk_cols: Any,
    chunk_mu: Any,
    chunk_h: Any,
    active_lut: Any,
    *,
    A: int,
    block_size: int = 11_000,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy reference implementation for correctness tests."""

    A = _as_int(A, name="A")
    block_size = _as_int(block_size, name="block_size")
    offs = np.asarray(chunk_offs, dtype=np.int64)
    cols = np.asarray(chunk_cols, dtype=np.int32)
    mu = np.asarray(chunk_mu, dtype=np.complex64)
    h = np.asarray(chunk_h, dtype=np.float32)
    lut = np.asarray(active_lut, dtype=np.int16)

    if offs.ndim != 1:
        raise ValueError("chunk_offs must be 1D")
    if cols.shape != mu.shape or cols.shape != h.shape:
        raise ValueError("chunk_cols, chunk_mu, and chunk_h must have identical shapes")
    if lut.shape != (K_TOTAL_BLOCKS,):
        raise ValueError(f"active_lut must have shape ({K_TOTAL_BLOCKS},), got {tuple(lut.shape)}")

    N_chunk = int(offs.shape[0]) - 1
    mu_out = np.zeros((A, N_chunk, block_size), dtype=np.complex64)
    h_out = np.zeros((A, N_chunk, block_size), dtype=np.float32)

    for row in range(N_chunk):
        start = int(offs[row])
        end = int(offs[row + 1])
        for p in range(start, end):
            gcol = int(cols[p])
            gblk = gcol // block_size
            if gblk < 0 or gblk >= lut.shape[0]:
                continue
            slot = int(lut[gblk])
            if 0 <= slot < A:
                lcol = gcol - gblk * block_size
                mu_out[slot, row, lcol] = mu[p]
                h_out[slot, row, lcol] = h[p]

    return mu_out, h_out


def pack_csr_to_blocks_masked_dual_reference(
    chunk_offs: Any,
    chunk_cols: Any,
    chunk_mu: Any,
    chunk_h: Any,
    active_lut: Any,
    mask: Any,
    *,
    A: int,
    block_size: int = 11_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """NumPy reference for the dual full/half-set packer."""

    full_mu, full_h = pack_csr_to_blocks_reference(
        chunk_offs,
        chunk_cols,
        chunk_mu,
        chunk_h,
        active_lut,
        A=A,
        block_size=block_size,
    )
    offs = np.asarray(chunk_offs, dtype=np.int64)
    cols = np.asarray(chunk_cols, dtype=np.int32)
    mu = np.asarray(chunk_mu, dtype=np.complex64)
    h = np.asarray(chunk_h, dtype=np.float32)
    lut = np.asarray(active_lut, dtype=np.int16)
    mask = np.asarray(mask, dtype=bool)

    N_chunk = int(offs.shape[0]) - 1
    if mask.shape != (N_chunk,):
        raise ValueError(f"mask must have shape ({N_chunk},)")

    half_mu = np.zeros_like(full_mu)
    half_h = np.zeros_like(full_h)

    for row in range(N_chunk):
        if not mask[row]:
            continue
        start = int(offs[row])
        end = int(offs[row + 1])
        for p in range(start, end):
            gcol = int(cols[p])
            gblk = gcol // block_size
            if gblk < 0 or gblk >= lut.shape[0]:
                continue
            slot = int(lut[gblk])
            if 0 <= slot < A:
                lcol = gcol - gblk * block_size
                half_mu[slot, row, lcol] = mu[p]
                half_h[slot, row, lcol] = h[p]

    return full_mu, full_h, half_mu, half_h


__all__ = [
    "FixedNnzScratch",
    "build_gpu_pack_library",
    "gpu_pack",
    "gpu_pack_masked_dual",
    "pack_csr_to_blocks_reference",
    "pack_csr_to_blocks_masked_dual_reference",
    "register_gpu_pack_targets",
]
