#include <cstdlib>
#include <vector>

#include "mesh/mesh_types.h"

namespace repro {

std::vector<unsigned int> residual_magnitude_histogram(const std::vector<Vec3i>& residuals) {
  std::vector<unsigned int> histogram(33, 0);
  for (const Vec3i& r : residuals) {
    const unsigned int mag = static_cast<unsigned int>(
        std::max(std::max(std::abs(r.x), std::abs(r.y)), std::abs(r.z)));
    unsigned int bucket = 0;
    while (bucket + 1 < histogram.size() && (1u << bucket) < mag) {
      ++bucket;
    }
    ++histogram[bucket];
  }
  return histogram;
}

}  // namespace repro
