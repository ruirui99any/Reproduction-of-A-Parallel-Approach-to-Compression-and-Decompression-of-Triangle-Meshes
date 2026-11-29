#include "connectivity/opcodes.h"

namespace repro {

bool operation_creates_triangle(OpCode code) {
  return code == OpCode::NewVertex || code == OpCode::DeltaNewVertex ||
         code == OpCode::Connect || code == OpCode::ConnectNext;
}

}  // namespace repro
