#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gpu/device_arrays.h"

int main() {
  {
    const std::vector<std::uint8_t> input;
    const auto encoded = repro::arithmetic_encode_bytes(input);
    const auto decoded = repro::arithmetic_decode_bytes(encoded, input.size());
    assert(decoded == input);
  }
  {
    const std::vector<std::uint8_t> input = {
        1, 1, 1, 4, 0, 2, 3, 4, 5, 0, 0, 1, 4, 4, 0, 5,
    };
    const auto encoded = repro::arithmetic_encode_bytes(input);
    const auto decoded = repro::arithmetic_decode_bytes(encoded, input.size());
    assert(decoded == input);
  }
  {
    const std::vector<std::uint32_t> input = {
        0u, 1u, 2u, 255u, 256u, 65535u, 65536u, 123456789u, 0xffffffffu,
    };
    const auto encoded = repro::arithmetic_encode_u32_stream(input);
    const auto decoded = repro::arithmetic_decode_u32_stream(encoded, input.size());
    assert(decoded == input);
  }
  {
    std::vector<std::uint8_t> input(70000);
    std::uint32_t state = 0x12345678u;
    for (std::size_t i = 0; i < input.size(); ++i) {
      state = state * 1664525u + 1013904223u;
      input[i] = static_cast<std::uint8_t>((state >> 24u) ^ (i & 0xffu));
    }
    const auto encoded = repro::arithmetic_encode_bytes(input);
    const auto decoded = repro::arithmetic_decode_bytes(encoded, input.size());
    assert(decoded == input);
  }
  {
    std::vector<std::uint32_t> input(20000);
    std::uint32_t state = 0x87654321u;
    for (std::size_t i = 0; i < input.size(); ++i) {
      state = state * 1103515245u + 12345u;
      if ((i % 5u) == 0u) {
        input[i] = 0;
      } else if ((i % 5u) == 1u) {
        input[i] = state & 0xffu;
      } else if ((i % 5u) == 2u) {
        input[i] = state & 0xffffu;
      } else {
        input[i] = state;
      }
    }
    const auto encoded = repro::arithmetic_encode_u32_stream(input);
    const auto decoded = repro::arithmetic_decode_u32_stream(encoded, input.size());
    assert(decoded == input);
  }
  {
    bool threw = false;
    try {
      (void)repro::arithmetic_decode_bytes(std::vector<std::uint8_t>{0, 1, 2, 3}, 1);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }
  return 0;
}
