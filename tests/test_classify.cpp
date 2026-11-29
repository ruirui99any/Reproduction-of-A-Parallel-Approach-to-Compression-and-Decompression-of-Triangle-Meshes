#include <cassert>
#include <string>

#include "connectivity/opcodes.h"

int main() {
  assert(std::string(repro::opcode_name(repro::OpCode::Border)) == "BORDER");
  assert(std::string(repro::opcode_name(repro::OpCode::NewVertex)) == "NEW_VERTEX");
  assert(std::string(repro::opcode_name(repro::OpCode::DeltaNewVertex)) == "DELTA_NEW_VERTEX");
  assert(std::string(repro::opcode_name(repro::OpCode::Connect)) == "CONNECT");
  assert(std::string(repro::opcode_name(repro::OpCode::ConnectNext)) == "CONNECT_NEXT");
  assert(std::string(repro::opcode_name(repro::OpCode::Close)) == "CLOSE");
  return 0;
}

