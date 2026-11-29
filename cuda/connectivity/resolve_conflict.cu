#include <algorithm>
#include <limits>

#include "connectivity/opcodes.h"

namespace repro {

int resolve_creator_min(int current_creator, int candidate_thread_id) {
  if (current_creator < 0) {
    current_creator = std::numeric_limits<int>::max();
  }
  return std::min(current_creator, candidate_thread_id);
}

OpCode resolve_face_conflict(OpCode proposed,
                             int thread_id,
                             int creator_thread_id,
                             int creator_count) {
  if (creator_count <= 1 || proposed == OpCode::Border) {
    return proposed;
  }
  if (thread_id == creator_thread_id) {
    return OpCode::ConnectNext;
  }
  return creator_count >= 3 ? OpCode::Close : OpCode::Border;
}

}  // namespace repro
