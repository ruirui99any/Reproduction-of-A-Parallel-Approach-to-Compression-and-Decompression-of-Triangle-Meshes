#pragma once

#include <cstddef>
#include <vector>

#include "connectivity/opcodes.h"

namespace repro {

struct CodeBuffer {
  std::vector<Operation> operations;
};

struct OperationCounts {
  std::size_t border = 0;
  std::size_t new_vertex = 0;
  std::size_t delta_new_vertex = 0;
  std::size_t connect = 0;
  std::size_t connect_next = 0;
  std::size_t close = 0;
};

}  // namespace repro
