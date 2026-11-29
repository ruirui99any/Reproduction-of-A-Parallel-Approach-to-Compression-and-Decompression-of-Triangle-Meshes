#include "geometry/quantize.h"

namespace repro {

Vec3f dequantize_one_vertex(Vec3u vertex, const QuantizationParams& params) {
  const double max_q = params.bits >= 32 ? 4294967295.0 : static_cast<double>((1u << params.bits) - 1u);
  const double rx = static_cast<double>(params.bbox.max.x) - params.bbox.min.x;
  const double ry = static_cast<double>(params.bbox.max.y) - params.bbox.min.y;
  const double rz = static_cast<double>(params.bbox.max.z) - params.bbox.min.z;
  return Vec3f{
      static_cast<float>(params.bbox.min.x + (static_cast<double>(vertex.x) / max_q) * rx),
      static_cast<float>(params.bbox.min.y + (static_cast<double>(vertex.y) / max_q) * ry),
      static_cast<float>(params.bbox.min.z + (static_cast<double>(vertex.z) / max_q) * rz),
  };
}

}  // namespace repro
