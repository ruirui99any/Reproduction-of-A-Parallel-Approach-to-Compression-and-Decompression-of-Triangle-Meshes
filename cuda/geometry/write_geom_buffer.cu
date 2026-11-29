#include <vector>

#include "mesh/mesh_types.h"

namespace repro {

std::vector<Vec3i> append_geometry_residual(const std::vector<Vec3i>& existing,
                                            const Vec3i& residual) {
  std::vector<Vec3i> out = existing;
  out.push_back(residual);
  return out;
}

}  // namespace repro
