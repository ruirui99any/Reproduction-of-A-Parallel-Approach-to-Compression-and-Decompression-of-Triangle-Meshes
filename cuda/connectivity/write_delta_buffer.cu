#include <vector>

#include "connectivity/opcodes.h"

namespace repro {

std::vector<int> collect_topology_delta_buffer(const std::vector<Operation>& operations) {
  std::vector<int> out;
  for (const Operation& op : operations) {
    if (op.code == OpCode::Connect || op.code == OpCode::ConnectNext ||
        op.code == OpCode::DeltaNewVertex) {
      out.push_back(op.delta);
    }
  }
  return out;
}

}  // namespace repro
