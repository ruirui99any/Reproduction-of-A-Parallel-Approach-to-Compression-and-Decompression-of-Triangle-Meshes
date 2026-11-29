#include "mesh/active_border_update.h"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>

#include "mesh/halfedge_types.h"

namespace repro {
namespace {

int third_vertex_across_edge(const Face& face, int a, int b) {
  for (int i = 0; i < 3; ++i) {
    const int v = face.v[i];
    if (v != a && v != b) {
      return v;
    }
  }
  return face.v[0];
}

bool matches_noncreator_active_edge(const TopologyCreatedFace& created,
                                    const TopologyActiveEdge& candidate,
                                    const std::vector<TopologyActiveEdge>& active,
                                    const std::vector<int>& active_target_face) {
  if (created.face_creator_count <= 1) {
    return false;
  }
  const int cs = candidate.original_start >= 0 ? candidate.original_start : candidate.decoded_start;
  const int ce = candidate.original_end >= 0 ? candidate.original_end : candidate.decoded_end;
  const std::uint64_t candidate_key = topology_undirected_key(cs, ce);
  for (std::size_t j = 0; j < active.size(); ++j) {
    if (j == created.edge_index) {
      continue;
    }
    const int group_face =
        created.logical_target_face >= 0 ? created.logical_target_face : created.target_face;
    if (j >= active_target_face.size() || active_target_face[j] != group_face) {
      continue;
    }
    const int as =
        active[j].original_start >= 0 ? active[j].original_start : active[j].decoded_start;
    const int ae = active[j].original_end >= 0 ? active[j].original_end : active[j].decoded_end;
    const std::uint64_t active_key = topology_undirected_key(as, ae);
    if (active_key == candidate_key) {
      return true;
    }
  }
  return false;
}

TopologyActiveEdge make_candidate_edge(const TopologyCreatedFace& created,
                                       const Face& face,
                                       int edge_slot,
                                       bool flip) {
  const int local_edge = edge_slot == 1 ? (created.opp_local + 1) % 3 : (created.opp_local + 2) % 3;
  TopologyActiveEdge candidate;
  candidate.he = he_index(created.target_face, local_edge);
  if (edge_slot == 1) {
    if (flip) {
      candidate.decoded_start = created.active_edge.decoded_end;
      candidate.decoded_end = created.decoded_target;
      candidate.decoded_prev = created.active_edge.decoded_start;
    } else {
      candidate.decoded_start = created.active_edge.decoded_start;
      candidate.decoded_end = created.decoded_target;
      candidate.decoded_prev = created.active_edge.decoded_end;
    }
  } else {
    if (flip) {
      candidate.decoded_start = created.decoded_target;
      candidate.decoded_end = created.active_edge.decoded_start;
      candidate.decoded_prev = created.active_edge.decoded_end;
    } else {
      candidate.decoded_start = created.decoded_target;
      candidate.decoded_end = created.active_edge.decoded_end;
      candidate.decoded_prev = created.active_edge.decoded_start;
    }
  }
  candidate.original_start = he_start_vertex(face, local_edge);
  candidate.original_end = he_end_vertex(face, local_edge);
  candidate.original_prev =
      third_vertex_across_edge(face, candidate.original_start, candidate.original_end);
  return candidate;
}

bool face_has_undirected_edge(const Face& face, int a, int b) {
  for (int i = 0; i < 3; ++i) {
    const int v0 = face.v[i];
    const int v1 = face.v[(i + 1) % 3];
    if (topology_undirected_key(v0, v1) == topology_undirected_key(a, b)) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::uint64_t topology_undirected_key(int a, int b) {
  const int lo = a < b ? a : b;
  const int hi = a < b ? b : a;
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo)) << 32U) |
         static_cast<std::uint32_t>(hi);
}

bool is_internal_active_border_candidate(int he,
                                         int round_first_face,
                                         int round_face_count,
                                         const std::vector<int>& opp_he) {
  if (he >= 0 && static_cast<std::size_t>(he) < opp_he.size()) {
    const int opp = opp_he[static_cast<std::size_t>(he)];
    if (opp >= 0) {
      const int opp_face = he_face(opp);
      if (opp_face >= round_first_face && opp_face < round_first_face + round_face_count) {
        return true;
      }
    }
  }
  return false;
}

std::vector<TopologyActiveEdge> filter_active_border_updates(
    const std::vector<TopologyActiveEdge>& candidates,
    int round_first_face,
    int round_face_count,
    const std::vector<int>& opp_he) {
  std::unordered_map<std::uint64_t, int> undirected_counts;
  undirected_counts.reserve(candidates.size() * 2 + 1);
  for (const TopologyActiveEdge& edge : candidates) {
    ++undirected_counts[topology_undirected_key(edge.decoded_start, edge.decoded_end)];
  }

  std::vector<TopologyActiveEdge> out;
  out.reserve(candidates.size());
  for (const TopologyActiveEdge& edge : candidates) {
    if (is_internal_active_border_candidate(edge.he, round_first_face, round_face_count,
                                            opp_he)) {
      continue;
    }
    const std::uint64_t key = topology_undirected_key(edge.decoded_start, edge.decoded_end);
    const auto count_it = undirected_counts.find(key);
    if (count_it == undirected_counts.end() || count_it->second != 1) {
      continue;
    }
    out.push_back(edge);
  }
  return out;
}

std::vector<TopologyActiveEdge> build_topology_round_candidates(
    const std::vector<TopologyCreatedFace>& created_faces,
    const std::vector<TopologyActiveEdge>& active,
    const std::vector<int>& active_target_face,
    const std::vector<Face>& faces,
    const std::vector<int>& opp_he,
    const std::unordered_set<std::uint64_t>* connect_next_skip_edges) {
  (void)opp_he;
  std::vector<TopologyActiveEdge> candidates;
  candidates.reserve(created_faces.size() * 2);
  for (const TopologyCreatedFace& created : created_faces) {
    if (created.decoded_target < 0 || created.target_face < 0 ||
        static_cast<std::size_t>(created.target_face) >= faces.size()) {
      continue;
    }
    const Face& face = faces[static_cast<std::size_t>(created.target_face)];
    TopologyActiveEdge c1 = make_candidate_edge(created, face, 1, created.flip);
    TopologyActiveEdge c2 = make_candidate_edge(created, face, 2, created.flip);
    auto skip_connect_next = [&](const TopologyActiveEdge& candidate) {
      if (created.code != OpCode::ConnectNext || connect_next_skip_edges == nullptr) {
        return false;
      }
      return connect_next_skip_edges->find(
                 topology_undirected_key(candidate.decoded_start, candidate.decoded_end)) !=
             connect_next_skip_edges->end();
    };
    if (!matches_noncreator_active_edge(created, c1, active, active_target_face) &&
        !skip_connect_next(c1)) {
      candidates.push_back(c1);
    }
    if ((created.code != OpCode::ConnectNext ||
         !matches_noncreator_active_edge(created, c2, active, active_target_face)) &&
        !skip_connect_next(c2)) {
      candidates.push_back(c2);
    }
  }
  return candidates;
}

}  // namespace repro
