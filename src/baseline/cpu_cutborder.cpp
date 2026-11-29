#include "connectivity/code_buffer.h"
#include "mesh/halfedge_types.h"

#include <queue>
#include <vector>

namespace repro {

CpuTraversalStats run_cpu_face_bfs_baseline(const HalfEdgeMesh& mesh, const std::vector<int>& seeds) {
  CpuTraversalStats stats;
  const std::size_t face_count = mesh.faces.size();
  std::vector<unsigned char> visited(face_count, 0);
  std::queue<int> q;
  for (int seed : seeds) {
    if (seed >= 0 && static_cast<std::size_t>(seed) < face_count && !visited[seed]) {
      visited[seed] = 1;
      q.push(seed);
    }
  }
  if (q.empty() && face_count > 0) {
    visited[0] = 1;
    q.push(0);
  }
  while (!q.empty()) {
    const std::size_t level_count = q.size();
    ++stats.traversal_rounds;
    for (std::size_t i = 0; i < level_count; ++i) {
      const int f = q.front();
      q.pop();
      ++stats.visited_faces;
      for (int e = 0; e < 3; ++e) {
        const int opp = mesh.opp_he[he_index(f, e)];
        if (opp < 0) {
          ++stats.border_ops;
          continue;
        }
        const int nf = he_face(opp);
        if (!visited[nf]) {
          visited[nf] = 1;
          q.push(nf);
        } else {
          ++stats.connect_like_ops;
        }
      }
    }
  }
  for (std::size_t f = 0; f < face_count; ++f) {
    if (!visited[f]) {
      visited[f] = 1;
      q.push(static_cast<int>(f));
      while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        ++stats.visited_faces;
        for (int e = 0; e < 3; ++e) {
          const int opp = mesh.opp_he[he_index(cur, e)];
          if (opp < 0) {
            ++stats.border_ops;
            continue;
          }
          const int nf = he_face(opp);
          if (!visited[nf]) {
            visited[nf] = 1;
            q.push(nf);
          }
        }
      }
    }
  }
  return stats;
}

}  // namespace repro
