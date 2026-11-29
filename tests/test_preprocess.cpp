#include <cassert>

#include "mesh/halfedge_types.h"
#include "mesh/mesh_types.h"

int main() {
  repro::Mesh mesh;
  mesh.vertices = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {0.0f, -1.0f, 0.0f},
      {0.5f, 0.0f, 1.0f},
  };
  mesh.normals.assign(mesh.vertices.size(), repro::Vec3f{0.0f, 0.0f, 1.0f});
  mesh.colors.assign(mesh.vertices.size(), repro::Vec3f{0.5f, 0.5f, 0.5f});
  mesh.faces = {
      repro::Face{{0, 1, 2}},
      repro::Face{{1, 0, 3}},
      repro::Face{{0, 1, 4}},
      repro::Face{{0, 1, 2}},
      repro::Face{{2, 2, 3}},
  };

  repro::HalfEdgeMesh before_halfedge;
  const auto before = repro::build_cpu_halfedge(mesh, before_halfedge);
  assert(before.nonmanifold_edges == 1);

  repro::MeshPreprocessStats stats;
  const repro::Mesh clean = repro::preprocess_nonmanifold(mesh, &stats);
  assert(stats.removed_duplicate_faces == 1);
  assert(stats.removed_degenerate_faces == 1);
  assert(stats.nonmanifold_edges_before == 1);
  assert(stats.duplicated_vertices_for_edges >= 2);
  assert(clean.normals.size() == clean.vertices.size());
  assert(clean.colors.size() == clean.vertices.size());

  repro::HalfEdgeMesh after_halfedge;
  const auto after = repro::build_cpu_halfedge(clean, after_halfedge);
  assert(after.nonmanifold_edges == 0);
  return 0;
}
