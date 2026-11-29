#include "mesh/mesh_types.h"

#include <algorithm>

namespace repro {

BoundingBox compute_bounding_box(const std::vector<Vec3f>& vertices) {
  BoundingBox box;
  if (vertices.empty()) {
    box.min = Vec3f{};
    box.max = Vec3f{};
    return box;
  }
  for (const auto& v : vertices) {
    box.min.x = std::min(box.min.x, v.x);
    box.min.y = std::min(box.min.y, v.y);
    box.min.z = std::min(box.min.z, v.z);
    box.max.x = std::max(box.max.x, v.x);
    box.max.y = std::max(box.max.y, v.y);
    box.max.z = std::max(box.max.z, v.z);
  }
  return box;
}

MeshInfo describe_mesh(const Mesh& mesh) {
  MeshInfo info;
  info.vertex_count = mesh.vertices.size();
  info.face_count = mesh.faces.size();
  info.has_normals = mesh.normals.size() == mesh.vertices.size();
  info.has_texcoords = mesh.texcoords.size() == mesh.vertices.size();
  info.has_colors = mesh.colors.size() == mesh.vertices.size();
  info.has_scalar_attributes = mesh.scalar_attributes.size() == mesh.vertices.size();
  info.bbox = compute_bounding_box(mesh.vertices);
  return info;
}

}  // namespace repro
