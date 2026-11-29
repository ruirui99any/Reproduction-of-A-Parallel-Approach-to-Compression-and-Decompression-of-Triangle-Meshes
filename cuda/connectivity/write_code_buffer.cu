#include <cstdint>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/scan.h>

#include "connectivity/opcodes.h"
#include "gpu/cuda_common.h"
#include "gpu/device_arrays.h"

namespace repro {
namespace {

constexpr std::uint8_t kCodeMaskDevice = 0x0f;
constexpr std::uint8_t kFlipFlagDevice = 0x80;
constexpr std::uint8_t kSuppressedBorderFlagDevice = 0x40;

__device__ bool has_topology_delta_device(std::uint8_t code) {
  return code == static_cast<std::uint8_t>(OpCode::DeltaNewVertex) ||
         code == static_cast<std::uint8_t>(OpCode::Connect) ||
         code == static_cast<std::uint8_t>(OpCode::ConnectNext);
}

__global__ void mark_operation_streams_kernel(const GpuOperationDisk* operations,
                                              const unsigned char* round_last,
                                              int count,
                                              int* keep_code,
                                              int* has_delta,
                                              int* has_residual,
                                              unsigned char* suppress_next_border) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const std::uint8_t code = operations[i].code & kCodeMaskDevice;
  const bool current_is_border = code == static_cast<std::uint8_t>(OpCode::Border);
  const bool previous_suppresses =
      i > 0 && !round_last[i - 1] &&
      ((operations[i - 1].code & kCodeMaskDevice) ==
       static_cast<std::uint8_t>(OpCode::ConnectNext)) &&
      current_is_border;
  const bool suppress =
      code == static_cast<std::uint8_t>(OpCode::ConnectNext) &&
      !round_last[i] &&
      ((operations[i + 1].code & kCodeMaskDevice) ==
       static_cast<std::uint8_t>(OpCode::Border));

  keep_code[i] = previous_suppresses ? 0 : 1;
  has_delta[i] = has_topology_delta_device(code) ? 1 : 0;
  has_residual[i] = code == static_cast<std::uint8_t>(OpCode::NewVertex) ? 1 : 0;
  suppress_next_border[i] = suppress ? 1 : 0;
}

__global__ void scatter_operation_streams_kernel(const GpuOperationDisk* operations,
                                                 int count,
                                                 const int* keep_code,
                                                 const int* has_delta,
                                                 const int* has_residual,
                                                 const unsigned char* suppress_next_border,
                                                 const int* code_offsets,
                                                 const int* delta_offsets,
                                                 const int* residual_offsets,
                                                 std::uint8_t* codes,
                                                 int* deltas,
                                                 Vec3i* residuals) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const GpuOperationDisk op = operations[i];
  if (keep_code[i]) {
    std::uint8_t packed = op.code & kCodeMaskDevice;
    if (op.flip) {
      packed |= kFlipFlagDevice;
    }
    if (suppress_next_border[i]) {
      packed |= kSuppressedBorderFlagDevice;
    }
    codes[code_offsets[i]] = packed;
  }
  if (has_delta[i]) {
    deltas[delta_offsets[i]] = op.delta;
  }
  if (has_residual[i]) {
    residuals[residual_offsets[i]] = op.residual;
  }
}

std::vector<unsigned char> build_round_last_flags(
    const std::vector<std::uint32_t>& round_active_counts,
    std::size_t operation_count) {
  std::vector<unsigned char> round_last(operation_count, 0);
  std::size_t cursor = 0;
  for (std::uint32_t active_count : round_active_counts) {
    if (active_count == 0) {
      continue;
    }
    cursor += active_count;
    if (cursor > operation_count) {
      throw std::runtime_error("round operation counts exceed operation stream size");
    }
    round_last[cursor - 1] = 1;
  }
  if (cursor != operation_count) {
    throw std::runtime_error("round operation counts do not match operation stream size");
  }
  return round_last;
}

int compacted_count(const thrust::device_vector<int>& flags,
                    const thrust::device_vector<int>& offsets) {
  if (flags.empty()) {
    return 0;
  }
  int last_offset = 0;
  int last_flag = 0;
  thrust::copy(offsets.end() - 1, offsets.end(), &last_offset);
  thrust::copy(flags.end() - 1, flags.end(), &last_flag);
  return last_offset + last_flag;
}

}  // namespace

std::vector<std::uint8_t> pack_code_buffer(const std::vector<Operation>& operations) {
  std::vector<std::uint8_t> out;
  out.reserve(operations.size());
  for (const Operation& op : operations) {
    std::uint8_t code = static_cast<std::uint8_t>(op.code);
    if (op.flip) {
      code |= 0x80u;
    }
    out.push_back(code);
  }
  return out;
}

GpuPackedOperationStreams gpu_pack_operation_streams(
    const std::vector<std::uint32_t>& round_active_counts,
    const std::vector<GpuOperationDisk>& operations) {
  GpuPackedOperationStreams out;
  if (operations.empty()) {
    return out;
  }

  const std::vector<unsigned char> round_last =
      build_round_last_flags(round_active_counts, operations.size());
  const int count = static_cast<int>(operations.size());
  thrust::device_vector<GpuOperationDisk> d_operations(operations.begin(), operations.end());
  thrust::device_vector<unsigned char> d_round_last(round_last.begin(), round_last.end());
  thrust::device_vector<int> d_keep_code(operations.size());
  thrust::device_vector<int> d_has_delta(operations.size());
  thrust::device_vector<int> d_has_residual(operations.size());
  thrust::device_vector<unsigned char> d_suppress_next_border(operations.size());

  const int blocks = (count + kDefaultBlockSize - 1) / kDefaultBlockSize;
  mark_operation_streams_kernel<<<blocks, kDefaultBlockSize>>>(
      thrust::raw_pointer_cast(d_operations.data()),
      thrust::raw_pointer_cast(d_round_last.data()), count,
      thrust::raw_pointer_cast(d_keep_code.data()),
      thrust::raw_pointer_cast(d_has_delta.data()),
      thrust::raw_pointer_cast(d_has_residual.data()),
      thrust::raw_pointer_cast(d_suppress_next_border.data()));
  CHECK_CUDA(cudaGetLastError());

  thrust::device_vector<int> d_code_offsets(operations.size());
  thrust::device_vector<int> d_delta_offsets(operations.size());
  thrust::device_vector<int> d_residual_offsets(operations.size());
  thrust::exclusive_scan(d_keep_code.begin(), d_keep_code.end(), d_code_offsets.begin());
  thrust::exclusive_scan(d_has_delta.begin(), d_has_delta.end(), d_delta_offsets.begin());
  thrust::exclusive_scan(d_has_residual.begin(), d_has_residual.end(), d_residual_offsets.begin());

  const int code_count = compacted_count(d_keep_code, d_code_offsets);
  const int delta_count = compacted_count(d_has_delta, d_delta_offsets);
  const int residual_count = compacted_count(d_has_residual, d_residual_offsets);

  thrust::device_vector<std::uint8_t> d_codes(static_cast<std::size_t>(code_count));
  thrust::device_vector<int> d_deltas(static_cast<std::size_t>(delta_count));
  thrust::device_vector<Vec3i> d_residuals(static_cast<std::size_t>(residual_count));

  scatter_operation_streams_kernel<<<blocks, kDefaultBlockSize>>>(
      thrust::raw_pointer_cast(d_operations.data()), count,
      thrust::raw_pointer_cast(d_keep_code.data()),
      thrust::raw_pointer_cast(d_has_delta.data()),
      thrust::raw_pointer_cast(d_has_residual.data()),
      thrust::raw_pointer_cast(d_suppress_next_border.data()),
      thrust::raw_pointer_cast(d_code_offsets.data()),
      thrust::raw_pointer_cast(d_delta_offsets.data()),
      thrust::raw_pointer_cast(d_residual_offsets.data()),
      thrust::raw_pointer_cast(d_codes.data()),
      thrust::raw_pointer_cast(d_deltas.data()),
      thrust::raw_pointer_cast(d_residuals.data()));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  out.codes.resize(static_cast<std::size_t>(code_count));
  out.deltas.resize(static_cast<std::size_t>(delta_count));
  out.residuals.resize(static_cast<std::size_t>(residual_count));
  thrust::copy(d_codes.begin(), d_codes.end(), out.codes.begin());
  thrust::copy(d_deltas.begin(), d_deltas.end(), out.deltas.begin());
  thrust::copy(d_residuals.begin(), d_residuals.end(), out.residuals.begin());
  return out;
}

}  // namespace repro
