#pragma once

#include <vector>

namespace repro {

struct ActiveEdge {
  int face_id = -1;
  int local_edge = -1;
  int v_start = -1;
  int v_end = -1;
};

struct ActiveBorder {
  std::vector<ActiveEdge> edges;
  int iteration = 0;
};

std::vector<int> select_uniform_seed_faces(int face_count, int seed_count);

}  // namespace repro
