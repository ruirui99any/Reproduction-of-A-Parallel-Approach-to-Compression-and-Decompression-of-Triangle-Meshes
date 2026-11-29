#include "gpu/device_arrays.h"

namespace repro {

std::vector<Operation> remove_redundant_borders_after_connect_next(
    const std::vector<Operation>& input) {
  std::vector<Operation> output;
  output.reserve(input.size());
  bool previous_was_connect_next = false;
  for (const Operation& op : input) {
    if (previous_was_connect_next && op.code == OpCode::Border) {
      previous_was_connect_next = false;
      continue;
    }
    output.push_back(op);
    previous_was_connect_next = op.code == OpCode::ConnectNext;
  }
  return output;
}

}  // namespace repro
