#include "mesh/mesh_types.h"

namespace repro {

Vec3u apply_quantized_residual(const Vec3i& predicted, const Vec3i& residual) {
  return Vec3u{
      static_cast<unsigned int>(predicted.x + residual.x),
      static_cast<unsigned int>(predicted.y + residual.y),
      static_cast<unsigned int>(predicted.z + residual.z),
  };
}

}  // namespace repro
