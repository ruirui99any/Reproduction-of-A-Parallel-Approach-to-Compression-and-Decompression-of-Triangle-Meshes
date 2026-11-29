#include "gpu/device_arrays.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "gpu/cuda_common.h"

namespace repro {
namespace {

__device__ double axis_range_device(float min_value, float max_value) {
  const double range = static_cast<double>(max_value) - static_cast<double>(min_value);
  return range > 0.0 ? range : 1.0;
}

__device__ unsigned int clamp_quantized_device(double value, unsigned int max_value) {
  if (value <= 0.0) {
    return 0;
  }
  if (value >= static_cast<double>(max_value)) {
    return max_value;
  }
  return static_cast<unsigned int>(llround(value));
}

__global__ void quantize_roundtrip_kernel(const Vec3f* vertices,
                                          int n,
                                          BoundingBox bbox,
                                          int bits,
                                          double* abs_sum,
                                          double* sq_sum,
                                          double* max_abs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const unsigned int max_q =
      bits >= 32 ? 0xffffffffu : ((static_cast<unsigned int>(1) << bits) - 1u);
  const double rx = axis_range_device(bbox.min.x, bbox.max.x);
  const double ry = axis_range_device(bbox.min.y, bbox.max.y);
  const double rz = axis_range_device(bbox.min.z, bbox.max.z);
  const Vec3f v = vertices[i];
  const unsigned int qx =
      clamp_quantized_device((static_cast<double>(v.x) - bbox.min.x) / rx * max_q, max_q);
  const unsigned int qy =
      clamp_quantized_device((static_cast<double>(v.y) - bbox.min.y) / ry * max_q, max_q);
  const unsigned int qz =
      clamp_quantized_device((static_cast<double>(v.z) - bbox.min.z) / rz * max_q, max_q);
  const double denom = static_cast<double>(max_q);
  const double dx = static_cast<double>(v.x) - (bbox.min.x + (static_cast<double>(qx) / denom) * rx);
  const double dy = static_cast<double>(v.y) - (bbox.min.y + (static_cast<double>(qy) / denom) * ry);
  const double dz = static_cast<double>(v.z) - (bbox.min.z + (static_cast<double>(qz) / denom) * rz);
  const double ax = fabs(dx);
  const double ay = fabs(dy);
  const double az = fabs(dz);
  abs_sum[i] = ax + ay + az;
  sq_sum[i] = dx * dx + dy * dy + dz * dz;
  max_abs[i] = fmax(ax, fmax(ay, az));
}

__global__ void quantize_vertices_kernel(const Vec3f* vertices,
                                         int n,
                                         QuantizationParams params,
                                         Vec3u* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const unsigned int max_q =
      params.bits >= 32 ? 0xffffffffu : ((static_cast<unsigned int>(1) << params.bits) - 1u);
  const double rx = axis_range_device(params.bbox.min.x, params.bbox.max.x);
  const double ry = axis_range_device(params.bbox.min.y, params.bbox.max.y);
  const double rz = axis_range_device(params.bbox.min.z, params.bbox.max.z);
  const Vec3f v = vertices[i];
  out[i] = Vec3u{
      clamp_quantized_device((static_cast<double>(v.x) - params.bbox.min.x) / rx * max_q, max_q),
      clamp_quantized_device((static_cast<double>(v.y) - params.bbox.min.y) / ry * max_q, max_q),
      clamp_quantized_device((static_cast<double>(v.z) - params.bbox.min.z) / rz * max_q, max_q),
  };
}

__global__ void dequantize_vertices_kernel(const Vec3u* vertices,
                                           int n,
                                           QuantizationParams params,
                                           Vec3f* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const double max_q =
      params.bits >= 32 ? static_cast<double>(0xffffffffu)
                        : static_cast<double>((static_cast<unsigned int>(1) << params.bits) - 1u);
  const double rx = axis_range_device(params.bbox.min.x, params.bbox.max.x);
  const double ry = axis_range_device(params.bbox.min.y, params.bbox.max.y);
  const double rz = axis_range_device(params.bbox.min.z, params.bbox.max.z);
  const Vec3u v = vertices[i];
  out[i] = Vec3f{
      static_cast<float>(params.bbox.min.x + (static_cast<double>(v.x) / max_q) * rx),
      static_cast<float>(params.bbox.min.y + (static_cast<double>(v.y) / max_q) * ry),
      static_cast<float>(params.bbox.min.z + (static_cast<double>(v.z) / max_q) * rz),
  };
}

}  // namespace

GpuQuantizationReport gpu_quantize_roundtrip(const std::vector<Vec3f>& vertices,
                                             const BoundingBox& bbox,
                                             int bits) {
  GpuQuantizationReport report;
  if (vertices.empty()) {
    return report;
  }

  Vec3f* d_vertices = nullptr;
  double* d_abs_sum = nullptr;
  double* d_sq_sum = nullptr;
  double* d_max_abs = nullptr;
  cudaEvent_t start{};
  cudaEvent_t stop{};
  const std::size_t bytes_vertices = vertices.size() * sizeof(Vec3f);
  const std::size_t bytes_double = vertices.size() * sizeof(double);

  try {
    CHECK_CUDA(cudaMalloc(&d_vertices, bytes_vertices));
    CHECK_CUDA(cudaMalloc(&d_abs_sum, bytes_double));
    CHECK_CUDA(cudaMalloc(&d_sq_sum, bytes_double));
    CHECK_CUDA(cudaMalloc(&d_max_abs, bytes_double));
    CHECK_CUDA(cudaMemcpy(d_vertices, vertices.data(), bytes_vertices, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    const int n = static_cast<int>(vertices.size());
    const int blocks = (n + kDefaultBlockSize - 1) / kDefaultBlockSize;
    quantize_roundtrip_kernel<<<blocks, kDefaultBlockSize>>>(d_vertices, n, bbox, bits, d_abs_sum,
                                                             d_sq_sum, d_max_abs);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&report.milliseconds, start, stop));

    std::vector<double> abs_sum(vertices.size());
    std::vector<double> sq_sum(vertices.size());
    std::vector<double> max_abs(vertices.size());
    CHECK_CUDA(cudaMemcpy(abs_sum.data(), d_abs_sum, bytes_double, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sq_sum.data(), d_sq_sum, bytes_double, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(max_abs.data(), d_max_abs, bytes_double, cudaMemcpyDeviceToHost));
    double abs_total = 0.0;
    double sq_total = 0.0;
    double max_total = 0.0;
    for (std::size_t i = 0; i < vertices.size(); ++i) {
      abs_total += abs_sum[i];
      sq_total += sq_sum[i];
      max_total = std::max(max_total, max_abs[i]);
    }
    report.max_abs_error = max_total;
    report.mean_abs_error = abs_total / static_cast<double>(vertices.size() * 3);
    report.rmse = std::sqrt(sq_total / static_cast<double>(vertices.size() * 3));
  } catch (...) {
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    cudaFree(d_vertices);
    cudaFree(d_abs_sum);
    cudaFree(d_sq_sum);
    cudaFree(d_max_abs);
    throw;
  }

  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaFree(d_vertices));
  CHECK_CUDA(cudaFree(d_abs_sum));
  CHECK_CUDA(cudaFree(d_sq_sum));
  CHECK_CUDA(cudaFree(d_max_abs));
  return report;
}

std::vector<Vec3u> gpu_quantize_vertices(const std::vector<Vec3f>& vertices,
                                         const QuantizationParams& params) {
  std::vector<Vec3u> out(vertices.size());
  if (vertices.empty()) {
    return out;
  }

  static Vec3f* d_vertices = nullptr;
  static Vec3u* d_out = nullptr;
  static std::size_t device_capacity = 0;

  const std::size_t in_bytes = vertices.size() * sizeof(Vec3f);
  const std::size_t out_bytes = vertices.size() * sizeof(Vec3u);
  if (vertices.size() > device_capacity) {
    if (d_vertices != nullptr) {
      cudaFree(d_vertices);
      cudaFree(d_out);
    }
    CHECK_CUDA(cudaMalloc(&d_vertices, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_out, out_bytes));
    device_capacity = vertices.size();
  }
  CHECK_CUDA(cudaMemcpy(d_vertices, vertices.data(), in_bytes, cudaMemcpyHostToDevice));
  const int n = static_cast<int>(vertices.size());
  const int blocks = (n + kDefaultBlockSize - 1) / kDefaultBlockSize;
  quantize_vertices_kernel<<<blocks, kDefaultBlockSize>>>(d_vertices, n, params, d_out);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
  return out;
}

std::vector<Vec3f> gpu_dequantize_vertices(const std::vector<Vec3u>& vertices,
                                           const QuantizationParams& params) {
  std::vector<Vec3f> out(vertices.size());
  if (vertices.empty()) {
    return out;
  }

  Vec3u* d_vertices = nullptr;
  Vec3f* d_out = nullptr;
  const std::size_t in_bytes = vertices.size() * sizeof(Vec3u);
  const std::size_t out_bytes = vertices.size() * sizeof(Vec3f);
  try {
    CHECK_CUDA(cudaMalloc(&d_vertices, in_bytes));
    CHECK_CUDA(cudaMalloc(&d_out, out_bytes));
    CHECK_CUDA(cudaMemcpy(d_vertices, vertices.data(), in_bytes, cudaMemcpyHostToDevice));
    const int n = static_cast<int>(vertices.size());
    const int blocks = (n + kDefaultBlockSize - 1) / kDefaultBlockSize;
    dequantize_vertices_kernel<<<blocks, kDefaultBlockSize>>>(d_vertices, n, params, d_out);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
  } catch (...) {
    cudaFree(d_vertices);
    cudaFree(d_out);
    throw;
  }
  CHECK_CUDA(cudaFree(d_vertices));
  CHECK_CUDA(cudaFree(d_out));
  return out;
}

}  // namespace repro
