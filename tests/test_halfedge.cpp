#include <cassert>
#include <string>

#include "mesh/halfedge_types.h"

int main() {
  repro::Mesh mesh;
  mesh.vertices = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 1.0f},
  };
  mesh.faces = {
      repro::Face{{0, 2, 1}},
      repro::Face{{0, 1, 3}},
      repro::Face{{1, 2, 3}},
      repro::Face{{2, 0, 3}},
  };
  repro::HalfEdgeMesh halfedge;
  const auto stats = repro::build_cpu_halfedge(mesh, halfedge);
  assert(stats.boundary_halfedges == 0);
  assert(stats.internal_halfedges == 12);
  std::string error;
  assert(repro::validate_halfedge(halfedge, &error));
  assert(halfedge.opp_he[0] == 9);
  assert(halfedge.opp_he[1] == 6);
  assert(halfedge.opp_he[2] == 3);
  return 0;
}

