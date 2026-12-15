#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

inline ffi::Error CudaError(const char* where, cudaError_t err) {
  return ffi::Error::Internal(std::string(where) + ": " + cudaGetErrorString(err));
}

__global__ void AccumulateSparseFootprintsKernel(
    double* __restrict__ accum,
    const int32_t* __restrict__ acts,
    const float* __restrict__ footprints_h,
    const float* __restrict__ footprints_a,
    const bool* __restrict__ half0,
    const double* __restrict__ particle_weights,
    const int32_t* __restrict__ pair_lookup,
    int32_t n_images,
    int32_t cap,
    int32_t n_pixels,
    int32_t n_pairs,
    int32_t block_size,
    int32_t n_blocks) {
  const int32_t image_pixel = static_cast<int32_t>(blockIdx.x);
  const int32_t image = image_pixel / n_pixels;
  const int32_t pixel = image_pixel - image * n_pixels;
  if (image >= n_images) {
    return;
  }

  extern __shared__ unsigned char shared_raw[];
  int32_t* h_targets = reinterpret_cast<int32_t*>(shared_raw);
  int32_t* a_targets = h_targets + cap;
  float* h_values = reinterpret_cast<float*>(a_targets + cap);
  float* a_values = h_values + cap;
  int32_t* counts = reinterpret_cast<int32_t*>(a_values + cap);

  if (threadIdx.x < 2) {
    counts[threadIdx.x] = 0;
  }
  __syncthreads();

  const int64_t image_stride = static_cast<int64_t>(cap) * n_pixels;
  const int64_t image_offset = static_cast<int64_t>(image) * image_stride;
  const int64_t acts_offset = static_cast<int64_t>(image) * cap;
  for (int32_t target = static_cast<int32_t>(threadIdx.x);
       target < cap;
       target += static_cast<int32_t>(blockDim.x)) {
    const int64_t footprint_index =
        image_offset + static_cast<int64_t>(target) * n_pixels + pixel;
    const int32_t global_target = acts[acts_offset + target];
    const float value_h = footprints_h[footprint_index];
    if (value_h != 0.0f) {
      const int32_t slot = atomicAdd(&counts[0], 1);
      h_targets[slot] = global_target;
      h_values[slot] = value_h;
    }
    const float value_a = footprints_a[footprint_index];
    if (value_a != 0.0f) {
      const int32_t slot = atomicAdd(&counts[1], 1);
      a_targets[slot] = global_target;
      a_values[slot] = value_a;
    }
  }
  __syncthreads();

  const int32_t n_h = counts[0];
  const int32_t n_a = counts[1];
  const int64_t pair_stride =
      static_cast<int64_t>(block_size) * block_size;
  const int64_t family_stride = static_cast<int64_t>(n_pairs) * pair_stride;
  const double weight = particle_weights[image];
  const bool write_half = half0[image];

  const int32_t n_herm = n_h * n_h;
  for (int32_t item = static_cast<int32_t>(threadIdx.x);
       item < n_herm;
       item += static_cast<int32_t>(blockDim.x)) {
    const int32_t left = item / n_h;
    const int32_t right = item - left * n_h;
    const int32_t global_left = h_targets[left];
    const int32_t global_right = h_targets[right];
    const int32_t block_left = global_left / block_size;
    const int32_t block_right = global_right / block_size;
    if (block_left >= n_blocks || block_right >= n_blocks) {
      continue;
    }
    const int32_t pair = pair_lookup[block_left * n_blocks + block_right];
    if (pair < 0) {
      continue;
    }
    const int32_t local_left = global_left - block_left * block_size;
    const int32_t local_right = global_right - block_right * block_size;
    const int64_t output = static_cast<int64_t>(pair) * pair_stride +
                           static_cast<int64_t>(local_left) * block_size +
                           local_right;
    const double value = weight * static_cast<double>(h_values[left]) *
                         static_cast<double>(h_values[right]);
    atomicAdd(&accum[output], value);
    if (write_half) {
      atomicAdd(&accum[2 * family_stride + output], value);
    }
  }

  const int32_t n_pseudo = n_h * n_a;
  for (int32_t item = static_cast<int32_t>(threadIdx.x);
       item < n_pseudo;
       item += static_cast<int32_t>(blockDim.x)) {
    const int32_t left = item / n_a;
    const int32_t right = item - left * n_a;
    const int32_t global_left = h_targets[left];
    const int32_t global_right = a_targets[right];
    const int32_t block_left = global_left / block_size;
    const int32_t block_right = global_right / block_size;
    if (block_left >= n_blocks || block_right >= n_blocks) {
      continue;
    }
    const int32_t pair = pair_lookup[block_left * n_blocks + block_right];
    if (pair < 0) {
      continue;
    }
    const int32_t local_left = global_left - block_left * block_size;
    const int32_t local_right = global_right - block_right * block_size;
    const int64_t output = family_stride +
                           static_cast<int64_t>(pair) * pair_stride +
                           static_cast<int64_t>(local_left) * block_size +
                           local_right;
    const double value = weight * static_cast<double>(h_values[left]) *
                         static_cast<double>(a_values[right]);
    atomicAdd(&accum[output], value);
    if (write_half) {
      atomicAdd(&accum[2 * family_stride + output], value);
    }
  }
}

ffi::Error AccumulateSparseFootprintsHost(
    cudaStream_t stream,
    ffi::BufferR4<ffi::F64> accum,
    ffi::BufferR2<ffi::S32> acts,
    ffi::BufferR3<ffi::F32> footprints_h,
    ffi::BufferR3<ffi::F32> footprints_a,
    ffi::BufferR1<ffi::PRED> half0,
    ffi::BufferR1<ffi::F64> particle_weights,
    ffi::BufferR2<ffi::S32> pair_lookup,
    ffi::ResultBufferR4<ffi::F64> output) {
  const auto accum_dims = accum.dimensions();
  const auto output_dims = output->dimensions();
  const auto acts_dims = acts.dimensions();
  const auto h_dims = footprints_h.dimensions();
  const auto a_dims = footprints_a.dimensions();
  const auto half_dims = half0.dimensions();
  const auto weight_dims = particle_weights.dimensions();
  const auto lookup_dims = pair_lookup.dimensions();

  if (accum_dims[0] != output_dims[0] ||
      accum_dims[1] != output_dims[1] ||
      accum_dims[2] != output_dims[2] ||
      accum_dims[3] != output_dims[3] || accum_dims[0] != 4) {
    return ffi::Error::InvalidArgument("accumulator/output shape mismatch");
  }
  if (acts_dims[0] != h_dims[0] || acts_dims[1] != h_dims[1] ||
      a_dims[0] != h_dims[0] || a_dims[1] != h_dims[1] ||
      a_dims[2] != h_dims[2]) {
    return ffi::Error::InvalidArgument("footprint and target shapes mismatch");
  }
  if (half_dims[0] != acts_dims[0] || weight_dims[0] != acts_dims[0]) {
    return ffi::Error::InvalidArgument("per-image input shape mismatch");
  }
  if (lookup_dims[0] != lookup_dims[1] ||
      accum_dims[1] < 1 || accum_dims[2] != accum_dims[3]) {
    return ffi::Error::InvalidArgument("block lookup/accumulator shape mismatch");
  }
  if (accum.untyped_data() != output->untyped_data()) {
    return ffi::Error::InvalidArgument("accumulator output must alias input");
  }

  const int32_t n_images = static_cast<int32_t>(acts_dims[0]);
  const int32_t cap = static_cast<int32_t>(acts_dims[1]);
  const int32_t n_pixels = static_cast<int32_t>(h_dims[2]);
  const int32_t n_pairs = static_cast<int32_t>(accum_dims[1]);
  const int32_t block_size = static_cast<int32_t>(accum_dims[2]);
  const int32_t n_blocks = static_cast<int32_t>(lookup_dims[0]);
  if (n_images == 0 || n_pixels == 0) {
    return ffi::Error::Success();
  }

  constexpr int kThreads = 128;
  const int32_t grid = n_images * n_pixels;
  const size_t shared_bytes =
      static_cast<size_t>(cap) * (2 * sizeof(int32_t) + 2 * sizeof(float)) +
      2 * sizeof(int32_t);
  AccumulateSparseFootprintsKernel<<<grid, kThreads, shared_bytes, stream>>>(
      output->typed_data(),
      acts.typed_data(),
      footprints_h.typed_data(),
      footprints_a.typed_data(),
      half0.typed_data(),
      particle_weights.typed_data(),
      pair_lookup.typed_data(),
      n_images,
      cap,
      n_pixels,
      n_pairs,
      block_size,
      n_blocks);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return CudaError("AccumulateSparseFootprintsKernel", err);
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    AccumulateSparseFootprints,
    AccumulateSparseFootprintsHost,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR4<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR3<ffi::F32>>()
        .Arg<ffi::BufferR1<ffi::PRED>>()
        .Arg<ffi::BufferR1<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Ret<ffi::BufferR4<ffi::F64>>(),
    {xla::ffi::Traits::kCmdBufferCompatible});
