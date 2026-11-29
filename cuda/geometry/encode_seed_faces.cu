#include <vector>

#include "mesh/mesh_types.h"

namespace repro {

std::vector<Vec3u> gather_seed_quantized_vertices(const std::vector<Vec3u>& quantized,
                                                  const std::vector<Face>& seed_faces) {
  std::vector<Vec3u> out;
  out.reserve(seed_faces.size() * 3);
  for (const Face& face : seed_faces) {
    for (int v : face.v) {
      if (v >= 0 && static_cast<std::size_t>(v) < quantized.size()) {
        out.push_back(quantized[v]);
      }
    }
  }
  return out;
}

}  // namespace repro
