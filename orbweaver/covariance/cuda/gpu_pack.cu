#include <cstdint>
#include <limits>
#include <string>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

// Maximum number of M-blocks the kernel can handle. This is a compile-time
// ceiling on T = ceil(M / block_size). Larger values cost 2 bytes of register
// space per thread (for lut_local) — negligible. Bump this if you run at
// very small sigma (e.g. sigma=2 on box=192 gives T~90).
constexpr int kTotalBlocks = 128;

inline ffi::Error CudaError(const char* where, cudaError_t err) {
  return ffi::Error::Internal(std::string(where) + ": " + cudaGetErrorString(err));
}

inline ffi::Error ValidateCommonArgs(
    ffi::BufferR1<ffi::S64> chunk_offs,
    ffi::BufferR1<ffi::S32> chunk_cols,
    ffi::BufferR1<ffi::C64> chunk_mu,
    ffi::BufferR1<ffi::F32> chunk_h,
    ffi::BufferR1<ffi::S16> active_lut,
    ffi::ResultBufferR3<ffi::C64> mu_out,
    ffi::ResultBufferR3<ffi::F32> h_out,
    int64_t* n_rows,
    int64_t* n_active,
    int64_t* block_size,
    int64_t* block_stride,
    int64_t* row_stride) {
  const auto offs_dims = chunk_offs.dimensions();
  const auto lut_dims = active_lut.dimensions();
  const auto mu_dims = mu_out->dimensions();
  const auto h_dims = h_out->dimensions();

  const int64_t nnz_cap = static_cast<int64_t>(chunk_cols.element_count());
  if (chunk_mu.element_count() != static_cast<size_t>(nnz_cap) ||
      chunk_h.element_count() != static_cast<size_t>(nnz_cap)) {
    return ffi::Error::InvalidArgument(
        "chunk_cols, chunk_mu, and chunk_h must have identical 1D lengths");
  }

  if (lut_dims.size() != 1 || lut_dims[0] != kTotalBlocks) {
    return ffi::Error::InvalidArgument("active_lut shape mismatch with kTotalBlocks");
  }

  if (mu_dims[0] != h_dims[0] || mu_dims[1] != h_dims[1] ||
      mu_dims[2] != h_dims[2]) {
    return ffi::Error::InvalidArgument(
        "mu_out and h_out must have identical shapes");
  }

  *n_active = static_cast<int64_t>(mu_dims[0]);
  *n_rows = static_cast<int64_t>(mu_dims[1]);
  *block_size = static_cast<int64_t>(mu_dims[2]);

  if (*n_active < 1 || *n_active > kTotalBlocks) {
    return ffi::Error::InvalidArgument("output A dimension exceeds kTotalBlocks");
  }
  if (*block_size < 1 || *block_size > std::numeric_limits<int32_t>::max()) {
    return ffi::Error::InvalidArgument("block_size must be positive and fit in int32");
  }
  if (offs_dims.size() != 1 || offs_dims[0] != (*n_rows + 1)) {
    return ffi::Error::InvalidArgument(
        "chunk_offs must have shape (N_chunk + 1,) matching the outputs");
  }

  *row_stride = *block_size;
  *block_stride = (*n_rows) * (*block_size);
  return ffi::Error::Success();
}

__global__ void PackCsrToBlocksKernel(
    const int64_t* __restrict__ chunk_offs,
    const int32_t* __restrict__ chunk_cols,
    const float2* __restrict__ chunk_mu,
    const float* __restrict__ chunk_h,
    const int16_t* __restrict__ active_lut,
    int64_t n_rows,
    int32_t n_active,
    int32_t block_size,
    int64_t block_stride,
    int64_t row_stride,
    float2* __restrict__ mu_out,
    float* __restrict__ h_out) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n_rows) {
    return;
  }

  int16_t lut_local[kTotalBlocks];
#pragma unroll
  for (int i = 0; i < kTotalBlocks; ++i) {
    lut_local[i] = active_lut[i];
  }

  const int64_t start = chunk_offs[row];
  const int64_t end = chunk_offs[row + 1];

  for (int64_t p = start; p < end; ++p) {
    const int32_t global_col = chunk_cols[p];
    const int32_t global_block = global_col / block_size;
    if (static_cast<unsigned>(global_block) >= kTotalBlocks) {
      continue;
    }

    const int32_t active_slot = static_cast<int32_t>(lut_local[global_block]);
    if (active_slot < 0 || active_slot >= n_active) {
      continue;
    }

    const int32_t local_col = global_col - global_block * block_size;
    const int64_t out_idx = static_cast<int64_t>(active_slot) * block_stride +
                            row * row_stride +
                            static_cast<int64_t>(local_col);
    mu_out[out_idx] = chunk_mu[p];
    h_out[out_idx] = chunk_h[p];
  }
}

__global__ void PackCsrToBlocksMaskedDualKernel(
    const int64_t* __restrict__ chunk_offs,
    const int32_t* __restrict__ chunk_cols,
    const float2* __restrict__ chunk_mu,
    const float* __restrict__ chunk_h,
    const int16_t* __restrict__ active_lut,
    const bool* __restrict__ mask,
    int64_t n_rows,
    int32_t n_active,
    int32_t block_size,
    int64_t block_stride,
    int64_t row_stride,
    float2* __restrict__ mu_full,
    float* __restrict__ h_full,
    float2* __restrict__ mu_half,
    float* __restrict__ h_half) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n_rows) {
    return;
  }

  int16_t lut_local[kTotalBlocks];
#pragma unroll
  for (int i = 0; i < kTotalBlocks; ++i) {
    lut_local[i] = active_lut[i];
  }

  const bool write_half = mask[row];
  const int64_t start = chunk_offs[row];
  const int64_t end = chunk_offs[row + 1];

  for (int64_t p = start; p < end; ++p) {
    const int32_t global_col = chunk_cols[p];
    const int32_t global_block = global_col / block_size;
    if (static_cast<unsigned>(global_block) >= kTotalBlocks) {
      continue;
    }

    const int32_t active_slot = static_cast<int32_t>(lut_local[global_block]);
    if (active_slot < 0 || active_slot >= n_active) {
      continue;
    }

    const int32_t local_col = global_col - global_block * block_size;
    const int64_t out_idx = static_cast<int64_t>(active_slot) * block_stride +
                            row * row_stride +
                            static_cast<int64_t>(local_col);
    const float2 mu_val = chunk_mu[p];
    const float h_val = chunk_h[p];

    mu_full[out_idx] = mu_val;
    h_full[out_idx] = h_val;
    if (write_half) {
      mu_half[out_idx] = mu_val;
      h_half[out_idx] = h_val;
    }
  }
}

ffi::Error PackCsrToBlocksHost(
    cudaStream_t stream,
    ffi::BufferR1<ffi::S64> chunk_offs,
    ffi::BufferR1<ffi::S32> chunk_cols,
    ffi::BufferR1<ffi::C64> chunk_mu,
    ffi::BufferR1<ffi::F32> chunk_h,
    ffi::BufferR1<ffi::S16> active_lut,
    ffi::ResultBufferR3<ffi::C64> mu_out,
    ffi::ResultBufferR3<ffi::F32> h_out) {
  int64_t n_rows = 0;
  int64_t n_active = 0;
  int64_t block_size = 0;
  int64_t block_stride = 0;
  int64_t row_stride = 0;
  if (auto status = ValidateCommonArgs(
          chunk_offs,
          chunk_cols,
          chunk_mu,
          chunk_h,
          active_lut,
          mu_out,
          h_out,
          &n_rows,
          &n_active,
          &block_size,
          &block_stride,
          &row_stride);
      !status.success()) {
    return status;
  }

  cudaError_t err = cudaMemsetAsync(mu_out->untyped_data(), 0, mu_out->size_bytes(), stream);
  if (err != cudaSuccess) {
    return CudaError("cudaMemsetAsync(mu_out)", err);
  }
  err = cudaMemsetAsync(h_out->untyped_data(), 0, h_out->size_bytes(), stream);
  if (err != cudaSuccess) {
    return CudaError("cudaMemsetAsync(h_out)", err);
  }

  if (n_rows == 0) {
    return ffi::Error::Success();
  }

  constexpr int kThreadsPerBlock = 128;
  const int blocks = static_cast<int>((n_rows + kThreadsPerBlock - 1) / kThreadsPerBlock);

  PackCsrToBlocksKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      chunk_offs.typed_data(),
      chunk_cols.typed_data(),
      reinterpret_cast<const float2*>(chunk_mu.untyped_data()),
      chunk_h.typed_data(),
      active_lut.typed_data(),
      n_rows,
      static_cast<int32_t>(n_active),
      static_cast<int32_t>(block_size),
      block_stride,
      row_stride,
      reinterpret_cast<float2*>(mu_out->untyped_data()),
      h_out->typed_data());

  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return CudaError("PackCsrToBlocksKernel", err);
  }
  return ffi::Error::Success();
}

ffi::Error PackCsrToBlocksMaskedDualHost(
    cudaStream_t stream,
    ffi::BufferR1<ffi::S64> chunk_offs,
    ffi::BufferR1<ffi::S32> chunk_cols,
    ffi::BufferR1<ffi::C64> chunk_mu,
    ffi::BufferR1<ffi::F32> chunk_h,
    ffi::BufferR1<ffi::S16> active_lut,
    ffi::BufferR1<ffi::PRED> mask,
    ffi::ResultBufferR3<ffi::C64> mu_full,
    ffi::ResultBufferR3<ffi::F32> h_full,
    ffi::ResultBufferR3<ffi::C64> mu_half,
    ffi::ResultBufferR3<ffi::F32> h_half) {
  int64_t n_rows = 0;
  int64_t n_active = 0;
  int64_t block_size = 0;
  int64_t block_stride = 0;
  int64_t row_stride = 0;
  if (auto status = ValidateCommonArgs(
          chunk_offs,
          chunk_cols,
          chunk_mu,
          chunk_h,
          active_lut,
          mu_full,
          h_full,
          &n_rows,
          &n_active,
          &block_size,
          &block_stride,
          &row_stride);
      !status.success()) {
    return status;
  }

  const auto mask_dims = mask.dimensions();
  const auto mu_half_dims = mu_half->dimensions();
  const auto h_half_dims = h_half->dimensions();

  if (mask_dims.size() != 1 || mask_dims[0] != n_rows) {
    return ffi::Error::InvalidArgument("mask must have shape (N_chunk,)");
  }
  if (mu_half_dims[0] != n_active ||
      mu_half_dims[1] != n_rows ||
      mu_half_dims[2] != block_size ||
      h_half_dims[0] != mu_half_dims[0] ||
      h_half_dims[1] != mu_half_dims[1] ||
      h_half_dims[2] != mu_half_dims[2]) {
    return ffi::Error::InvalidArgument(
        "mu_half and h_half must match mu_full/h_full shapes");
  }

  cudaError_t err = cudaMemsetAsync(mu_full->untyped_data(), 0, mu_full->size_bytes(), stream);
  if (err != cudaSuccess) {
    return CudaError("cudaMemsetAsync(mu_full)", err);
  }
  err = cudaMemsetAsync(h_full->untyped_data(), 0, h_full->size_bytes(), stream);
  if (err != cudaSuccess) {
    return CudaError("cudaMemsetAsync(h_full)", err);
  }
  err = cudaMemsetAsync(mu_half->untyped_data(), 0, mu_half->size_bytes(), stream);
  if (err != cudaSuccess) {
    return CudaError("cudaMemsetAsync(mu_half)", err);
  }
  err = cudaMemsetAsync(h_half->untyped_data(), 0, h_half->size_bytes(), stream);
  if (err != cudaSuccess) {
    return CudaError("cudaMemsetAsync(h_half)", err);
  }

  if (n_rows == 0) {
    return ffi::Error::Success();
  }

  constexpr int kThreadsPerBlock = 128;
  const int blocks = static_cast<int>((n_rows + kThreadsPerBlock - 1) / kThreadsPerBlock);

  PackCsrToBlocksMaskedDualKernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
      chunk_offs.typed_data(),
      chunk_cols.typed_data(),
      reinterpret_cast<const float2*>(chunk_mu.untyped_data()),
      chunk_h.typed_data(),
      active_lut.typed_data(),
      mask.typed_data(),
      n_rows,
      static_cast<int32_t>(n_active),
      static_cast<int32_t>(block_size),
      block_stride,
      row_stride,
      reinterpret_cast<float2*>(mu_full->untyped_data()),
      h_full->typed_data(),
      reinterpret_cast<float2*>(mu_half->untyped_data()),
      h_half->typed_data());

  err = cudaGetLastError();
  if (err != cudaSuccess) {
    return CudaError("PackCsrToBlocksMaskedDualKernel", err);
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PackCsrToBlocks,
    PackCsrToBlocksHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR1<ffi::S64>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::C64>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S16>>()
        .Ret<ffi::BufferR3<ffi::C64>>()
        .Ret<ffi::BufferR3<ffi::F32>>(),
    {xla::ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    PackCsrToBlocksMaskedDual,
    PackCsrToBlocksMaskedDualHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR1<ffi::S64>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::C64>>()
        .Arg<ffi::BufferR1<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::S16>>()
        .Arg<ffi::BufferR1<ffi::PRED>>()
        .Ret<ffi::BufferR3<ffi::C64>>()
        .Ret<ffi::BufferR3<ffi::F32>>()
        .Ret<ffi::BufferR3<ffi::C64>>()
        .Ret<ffi::BufferR3<ffi::F32>>(),
    {xla::ffi::Traits::kCmdBufferCompatible});
