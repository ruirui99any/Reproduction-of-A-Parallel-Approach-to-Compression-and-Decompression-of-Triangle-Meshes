#include <cassert>
#include <cmath>

#include "geometry/quantize.h"

int main() {
  std::vector<repro::Vec3f> vertices = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 1.0f, 1.0f},
      {0.5f, 0.25f, 0.75f},
  };
  repro::QuantizationParams params;
  params.bits = 16;
  params.bbox = repro::compute_bounding_box(vertices);
  const auto q = repro::quantize_vertices(vertices, params);
  const auto r = repro::dequantize_vertices(q, params);
  const auto stats = repro::compute_quantization_stats(vertices, r, params.bits);
  assert(q.size() == vertices.size());
  assert(r.size() == vertices.size());
  assert(stats.max_abs_error < 1.0e-4);
  assert(std::abs(stats.geometry_bpv - 48.0) < 1.0e-9);
  return 0;
}

