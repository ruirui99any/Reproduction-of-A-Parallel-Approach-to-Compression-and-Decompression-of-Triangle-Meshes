#include "mesh/active_border.h"

namespace repro {

std::vector<int> initialize_seed_faces_for_pipeline(int face_count, int seed_count) {
  return select_uniform_seed_faces(face_count, seed_count);
}

}  // namespace repro
