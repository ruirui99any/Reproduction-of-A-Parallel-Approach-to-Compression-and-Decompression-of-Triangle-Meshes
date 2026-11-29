#include <vector>

#include "mesh/halfedge_types.h"

namespace repro {

std::vector<int> filter_next_active_border_edges(const HalfEdgeMesh& mesh,
                                                 const std::vector<int>& candidates,
                                                 const std::vector<unsigned char>& created_this_round) {
  std::vector<int> out;
  out.reserve(candidates.size());
  for (int he : candidates) {
    if (he < 0 || static_cast<std::size_t>(he) >= mesh.opp_he.size()) {
      continue;
    }
    const int opp = mesh.opp_he[he];
    if (opp >= 0 && static_cast<std::size_t>(he_face(opp)) < created_this_round.size() &&
        created_this_round[he_face(opp)]) {
      continue;
    }
    out.push_back(he);
  }
  return out;
}

}  // namespace repro
