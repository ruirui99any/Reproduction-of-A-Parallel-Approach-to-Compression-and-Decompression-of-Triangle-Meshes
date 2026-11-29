#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "connectivity/opcodes.h"
#include "mesh/mesh_types.h"

namespace repro {

// One directed active-border edge during topology encode/decode.
struct TopologyActiveEdge {
  int he = -1;
  int original_start = -1;
  int original_end = -1;
  int original_prev = -1;
  int decoded_start = -1;
  int decoded_end = -1;
  int decoded_prev = -1;
};

// Triangle created in the current round (paper Fig. 5 / section 2.1).
struct TopologyCreatedFace {
  std::size_t edge_index = 0;
  int target_face = -1;
  // Shared logical face id for multi-creator grouping (encode: original target_face).
  int logical_target_face = -1;
  int opp_local = -1;
  int face_creator_count = 1;
  TopologyActiveEdge active_edge;
  int decoded_target = -1;
  OpCode code = OpCode::Border;
  bool flip = false;
};

std::uint64_t topology_undirected_key(int a, int b);

// Paper section 2.1 step 5: opposite triangle was also created in this round.
bool is_internal_active_border_candidate(int he,
                                         int round_first_face,
                                         int round_face_count,
                                         const std::vector<int>& opp_he);

// Paper section 2.1 steps 5-6: remove internal + duplicate undirected edges, then compact.
std::vector<TopologyActiveEdge> filter_active_border_updates(
    const std::vector<TopologyActiveEdge>& candidates,
    int round_first_face,
    int round_face_count,
    const std::vector<int>& opp_he = {});

// Paper section 2.1 steps 1-4: build candidate edges from triangles created this round.
std::vector<TopologyActiveEdge> build_topology_round_candidates(
    const std::vector<TopologyCreatedFace>& created_faces,
    const std::vector<TopologyActiveEdge>& active,
    const std::vector<int>& active_target_face,
    const std::vector<Face>& faces,
    const std::vector<int>& opp_he,
    const std::unordered_set<std::uint64_t>* connect_next_skip_edges = nullptr);

}  // namespace repro
