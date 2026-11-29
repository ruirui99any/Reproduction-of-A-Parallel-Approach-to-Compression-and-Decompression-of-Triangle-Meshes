#pragma once

#include <cstdint>
#include <string>

namespace repro {

enum class OpCode : std::uint8_t {
  Border = 0,
  NewVertex = 1,
  DeltaNewVertex = 2,
  Connect = 3,
  ConnectNext = 4,
  Close = 5,
};

struct Operation {
  OpCode code = OpCode::Border;
  bool flip = false;
  int delta = 0;
  int geom_offset = -1;
};

inline const char* opcode_name(OpCode code) {
  switch (code) {
    case OpCode::Border:
      return "BORDER";
    case OpCode::NewVertex:
      return "NEW_VERTEX";
    case OpCode::DeltaNewVertex:
      return "DELTA_NEW_VERTEX";
    case OpCode::Connect:
      return "CONNECT";
    case OpCode::ConnectNext:
      return "CONNECT_NEXT";
    case OpCode::Close:
      return "CLOSE";
  }
  return "UNKNOWN";
}

}  // namespace repro

