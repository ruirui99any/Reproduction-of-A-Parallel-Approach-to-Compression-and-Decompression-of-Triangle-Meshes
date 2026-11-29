#include "mesh/halfedge_types.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>

#include "util/timer.h"

namespace repro {
namespace {

std::uint64_t directed_key(int a, int b) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32U) |
         static_cast<std::uint32_t>(b);
}

std::uint64_t undirected_key(int a, int b) {
  const int lo = std::min(a, b);
  const int hi = std::max(a, b);
  return directed_key(lo, hi);
}

}  // namespace

HalfEdgeStats build_cpu_halfedge(const Mesh& mesh, HalfEdgeMesh& out) {
  Timer timer;
  out.faces = mesh.faces;
  out.opp_he.assign(mesh.faces.size() * 3, -1);
  out.opp_same_direction.assign(mesh.faces.size() * 3, 0);

  std::unordered_map<std::uint64_t, int> directed;
  directed.reserve(mesh.faces.size() * 3);
  std::unordered_map<std::uint64_t, int> undirected_count;
  undirected_count.reserve(mesh.faces.size() * 3);

  HalfEdgeStats stats;
  stats.halfedge_count = mesh.faces.size() * 3;

  std::unordered_map<std::uint64_t, std::vector<int>> undirected_halfedges;
  undirected_halfedges.reserve(mesh.faces.size() * 3);

  for (std::size_t face_id = 0; face_id < mesh.faces.size(); ++face_id) {
    const auto& face = mesh.faces[face_id];
    for (int e = 0; e < 3; ++e) {
      const int a = he_start_vertex(face, e);
      const int b = he_end_vertex(face, e);
      const int he = he_index(static_cast<int>(face_id), e);
      const auto dkey = directed_key(a, b);
      if (directed.find(dkey) != directed.end()) {
        ++stats.duplicate_directed_edges;
      } else {
        directed.emplace(dkey, he);
      }
      const auto ukey = undirected_key(a, b);
      ++undirected_count[ukey];
      undirected_halfedges[ukey].push_back(he);
    }
  }

  for (const auto& [key, count] : undirected_count) {
    (void)key;
    if (count > 2) {
      ++stats.nonmanifold_edges;
    }
  }

  for (const auto& [key, halfedges] : undirected_halfedges) {
    (void)key;
    if (halfedges.size() == 1) {
      ++stats.boundary_halfedges;
      continue;
    }
    if (halfedges.size() != 2) {
      stats.boundary_halfedges += halfedges.size();
      continue;
    }
    const int he0 = halfedges[0];
    const int he1 = halfedges[1];
    const Face& f0 = mesh.faces[he_face(he0)];
    const Face& f1 = mesh.faces[he_face(he1)];
    const int a0 = he_start_vertex(f0, he_local_edge(he0));
    const int b0 = he_end_vertex(f0, he_local_edge(he0));
    const int a1 = he_start_vertex(f1, he_local_edge(he1));
    const int b1 = he_end_vertex(f1, he_local_edge(he1));
    out.opp_he[he0] = he1;
    out.opp_he[he1] = he0;
    out.opp_same_direction[he0] = (a0 == a1 && b0 == b1) ? 1 : 0;
    out.opp_same_direction[he1] = (a0 == a1 && b0 == b1) ? 1 : 0;
    stats.internal_halfedges += 2;
  }

  stats.build_ms = timer.elapsed_ms();
  return stats;
}

bool validate_halfedge(const HalfEdgeMesh& halfedge, std::string* error) {
  const int halfedge_count = static_cast<int>(halfedge.opp_he.size());
  if (halfedge.opp_he.size() != halfedge.faces.size() * 3) {
    if (error) *error = "opp_he size does not match face count";
    return false;
  }
  if (!halfedge.opp_same_direction.empty() &&
      halfedge.opp_same_direction.size() != halfedge.opp_he.size()) {
    if (error) *error = "opp_same_direction size does not match halfedge count";
    return false;
  }
  for (int he = 0; he < halfedge_count; ++he) {
    const int opp = halfedge.opp_he[he];
    if (opp < -1 || opp >= halfedge_count) {
      if (error) *error = "opp_he entry out of range at " + std::to_string(he);
      return false;
    }
    if (opp >= 0 && halfedge.opp_he[opp] != he) {
      if (error) *error = "opp_he is not symmetric at " + std::to_string(he);
      return false;
    }
  }
  return true;
}

}  // namespace repro
