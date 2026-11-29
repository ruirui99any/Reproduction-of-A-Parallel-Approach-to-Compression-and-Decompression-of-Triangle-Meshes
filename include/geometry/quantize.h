#pragma once

#include <cstdint>
#include <vector>

#include "mesh/mesh_types.h"

namespace repro {

struct QuantizationParams {
  int bits = 24;
  BoundingBox bbox;
};

struct QuantizationStats {
  double max_abs_error = 0.0;
  double mean_abs_error = 0.0;
  double rmse = 0.0;
  double quantize_ms = 0.0;
  double dequantize_ms = 0.0;
  std::uint64_t geometry_bits = 0;
  double geometry_bpv = 0.0;
};

std::vector<Vec3u> quantize_vertices(const std::vector<Vec3f>& vertices,
                                     const QuantizationParams& params);
std::vector<Vec3f> dequantize_vertices(const std::vector<Vec3u>& vertices,
                                       const QuantizationParams& params);
QuantizationStats compute_quantization_stats(const std::vector<Vec3f>& original,
                                             const std::vector<Vec3f>& reconstructed,
                                             int bits);

}  // namespace repro

