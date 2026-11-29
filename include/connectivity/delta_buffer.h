#pragma once

#include <vector>

namespace repro {

struct DeltaBuffer {
  std::vector<int> topology_delta;
  std::vector<int> creator_delta;
};

}  // namespace repro

