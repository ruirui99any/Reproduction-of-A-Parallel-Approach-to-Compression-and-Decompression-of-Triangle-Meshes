#pragma once

#include <vector>

#include "mesh/mesh_types.h"

namespace repro {

struct GeometryBuffer {
  std::vector<Vec3i> residuals;
  std::vector<Vec3u> quantized_vertices;
};

}  // namespace repro

