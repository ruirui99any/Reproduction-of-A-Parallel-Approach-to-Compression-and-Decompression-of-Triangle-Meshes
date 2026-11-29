#include <cstdint>
#include <vector>

#include "connectivity/opcodes.h"

namespace repro {

std::vector<Operation> unpack_code_buffer(const std::vector<std::uint8_t>& bytes) {
  std::vector<Operation> operations;
  operations.reserve(bytes.size());
  for (std::uint8_t byte : bytes) {
    Operation op;
    op.flip = (byte & 0x80u) != 0;
    op.code = static_cast<OpCode>(byte & 0x7fu);
    operations.push_back(op);
  }
  return operations;
}

}  // namespace repro
