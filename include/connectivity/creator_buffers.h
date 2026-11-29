#pragma once

#include <limits>
#include <vector>

namespace repro {

struct CreatorBuffers {
  std::vector<int> vertex_creator_id;
  std::vector<int> face_creator_id;
  std::vector<int> face_creator_count;
};

inline int unset_creator() {
  return std::numeric_limits<int>::max();
}

}  // namespace repro

