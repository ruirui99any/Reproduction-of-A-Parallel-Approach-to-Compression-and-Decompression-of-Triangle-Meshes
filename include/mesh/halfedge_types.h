#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "mesh/mesh_types.h"

namespace repro {

struct HalfEdgeMesh {
  std::vector<Face> faces;
  std::vector<int> opp_he;
  std::vector<unsigned char> opp_same_direction;
};

struct HalfEdgeStats {
  std::size_t halfedge_count = 0;
  std::size_t boundary_halfedges = 0;
  std::size_t internal_halfedges = 0;
  std::size_t nonmanifold_edges = 0;
  std::size_t duplicate_directed_edges = 0;
  double build_ms = 0.0;
};

struct CpuTraversalStats {
  std::size_t visited_faces = 0;
  std::size_t border_ops = 0;
  std::size_t connect_like_ops = 0;
  std::size_t traversal_rounds = 0;
};

inline int he_index(int face_id, int local_edge) {
  return 3 * face_id + local_edge;
}

inline int he_face(int he) {
  return he / 3;
}

inline int he_local_edge(int he) {
  return he % 3;
}

inline int face_vertex(const Face& face, int local_vertex) {
  return face.v[local_vertex % 3];
}

inline int he_start_vertex(const Face& face, int local_edge) {
  return face_vertex(face, local_edge);
}

inline int he_end_vertex(const Face& face, int local_edge) {
  return face_vertex(face, local_edge + 1);
}

HalfEdgeStats build_cpu_halfedge(const Mesh& mesh, HalfEdgeMesh& out);
bool validate_halfedge(const HalfEdgeMesh& halfedge, std::string* error);
CpuTraversalStats run_cpu_face_bfs_baseline(const HalfEdgeMesh& mesh,
                                            const std::vector<int>& seeds);

}  // namespace repro
