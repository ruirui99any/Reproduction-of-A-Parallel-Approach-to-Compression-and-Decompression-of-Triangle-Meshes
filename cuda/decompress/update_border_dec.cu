#include <vector>

#include "mesh/halfedge_types.h"

namespace repro {

std::vector<int> update_decode_active_border(const HalfEdgeMesh& mesh,
                                             const std::vector<int>& candidate_edges,
                                             const std::vector<unsigned char>& new_faces) {
  std::vector<int> out;
  out.reserve(candidate_edges.size());
  for (int he : candidate_edges) {
    const int opp = he >= 0 && static_cast<std::size_t>(he) < mesh.opp_he.size() ? mesh.opp_he[he] : -1;
    if (opp >= 0 && static_cast<std::size_t>(he_face(opp)) < new_faces.size() &&
        new_faces[he_face(opp)]) {
      continue;
    }
    if (he >= 0) {
      out.push_back(he);
    }
  }
  return out;
}

}  // namespace repro
