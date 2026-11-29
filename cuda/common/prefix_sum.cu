#include "gpu/device_arrays.h"

#include <thrust/device_vector.h>
#include <thrust/scan.h>

namespace repro {

std::vector<int> gpu_exclusive_scan_int(const std::vector<int>& input) {
  if (input.empty()) {
    return {};
  }
  thrust::device_vector<int> d_in(input.begin(), input.end());
  thrust::device_vector<int> d_out(input.size());
  thrust::exclusive_scan(d_in.begin(), d_in.end(), d_out.begin());
  std::vector<int> output(input.size());
  thrust::copy(d_out.begin(), d_out.end(), output.begin());
  return output;
}

}  // namespace repro
