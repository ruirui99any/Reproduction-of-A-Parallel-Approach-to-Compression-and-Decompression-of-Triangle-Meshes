#include "geometry/quantize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "util/timer.h"

namespace repro {
namespace {

double axis_range(float min_value, float max_value) {
  const double range = static_cast<double>(max_value) - static_cast<double>(min_value);
  return range > 0.0 ? range : 1.0;
}

unsigned int clamp_quantized(double value, unsigned int max_value) {
  if (value <= 0.0) {
    return 0;
  }
  if (value >= static_cast<double>(max_value)) {
    return max_value;
  }
  return static_cast<unsigned int>(std::llround(value));
}

}  // namespace

std::vector<Vec3u> quantize_vertices(const std::vector<Vec3f>& vertices,
                                     const QuantizationParams& params) {
  const unsigned int max_q =
      params.bits >= 32 ? std::numeric_limits<unsigned int>::max() : ((1u << params.bits) - 1u);
  const double rx = axis_range(params.bbox.min.x, params.bbox.max.x);
  const double ry = axis_range(params.bbox.min.y, params.bbox.max.y);
  const double rz = axis_range(params.bbox.min.z, params.bbox.max.z);

  std::vector<Vec3u> out;
  out.reserve(vertices.size());
  for (const auto& v : vertices) {
    out.push_back(Vec3u{
        clamp_quantized((static_cast<double>(v.x) - params.bbox.min.x) / rx * max_q, max_q),
        clamp_quantized((static_cast<double>(v.y) - params.bbox.min.y) / ry * max_q, max_q),
        clamp_quantized((static_cast<double>(v.z) - params.bbox.min.z) / rz * max_q, max_q),
    });
  }
  return out;
}

std::vector<Vec3f> dequantize_vertices(const std::vector<Vec3u>& vertices,
                                       const QuantizationParams& params) {
  const double max_q = params.bits >= 32 ? static_cast<double>(std::numeric_limits<unsigned int>::max())
                                         : static_cast<double>((1u << params.bits) - 1u);
  const double rx = axis_range(params.bbox.min.x, params.bbox.max.x);
  const double ry = axis_range(params.bbox.min.y, params.bbox.max.y);
  const double rz = axis_range(params.bbox.min.z, params.bbox.max.z);

  std::vector<Vec3f> out;
  out.reserve(vertices.size());
  for (const auto& v : vertices) {
    out.push_back(Vec3f{
        static_cast<float>(params.bbox.min.x + (static_cast<double>(v.x) / max_q) * rx),
        static_cast<float>(params.bbox.min.y + (static_cast<double>(v.y) / max_q) * ry),
        static_cast<float>(params.bbox.min.z + (static_cast<double>(v.z) / max_q) * rz),
    });
  }
  return out;
}

QuantizationStats compute_quantization_stats(const std::vector<Vec3f>& original,
                                             const std::vector<Vec3f>& reconstructed,
                                             int bits) {
  QuantizationStats stats;
  const std::size_t n = std::min(original.size(), reconstructed.size());
  if (n == 0) {
    return stats;
  }
  double abs_sum = 0.0;
  double sq_sum = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = static_cast<double>(original[i].x) - reconstructed[i].x;
    const double dy = static_cast<double>(original[i].y) - reconstructed[i].y;
    const double dz = static_cast<double>(original[i].z) - reconstructed[i].z;
    const double ax = std::abs(dx);
    const double ay = std::abs(dy);
    const double az = std::abs(dz);
    abs_sum += ax + ay + az;
    sq_sum += dx * dx + dy * dy + dz * dz;
    max_abs = std::max(max_abs, std::max(ax, std::max(ay, az)));
  }
  stats.max_abs_error = max_abs;
  stats.mean_abs_error = abs_sum / static_cast<double>(n * 3);
  stats.rmse = std::sqrt(sq_sum / static_cast<double>(n * 3));
  stats.geometry_bits = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(bits) * 3ULL;
  stats.geometry_bpv = static_cast<double>(stats.geometry_bits) / static_cast<double>(n);
  return stats;
}

}  // namespace repro

