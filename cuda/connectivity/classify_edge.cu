#include "connectivity/opcodes.h"

namespace repro {

OpCode classify_edge_operation(bool has_opposite_face,
                               bool opposite_face_already_visited,
                               bool opposite_vertex_already_seen) {
  if (!has_opposite_face || opposite_face_already_visited) {
    return OpCode::Border;
  }
  return opposite_vertex_already_seen ? OpCode::Connect : OpCode::NewVertex;
}

}  // namespace repro
