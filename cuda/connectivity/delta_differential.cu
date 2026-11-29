#include "gpu/device_arrays.h"

namespace repro {

std::vector<int> delta_differential_encode(const std::vector<int>& input) {
  std::vector<int> output;
  output.reserve(input.size());
  int previous = 0;
  for (int value : input) {
    output.push_back(value - previous);
    previous = value;
  }
  return output;
}

std::vector<int> delta_differential_decode(const std::vector<int>& input) {
  std::vector<int> output;
  output.reserve(input.size());
  int previous = 0;
  for (int value : input) {
    const int decoded = previous + value;
    output.push_back(decoded);
    previous = decoded;
  }
  return output;
}

}  // namespace repro
