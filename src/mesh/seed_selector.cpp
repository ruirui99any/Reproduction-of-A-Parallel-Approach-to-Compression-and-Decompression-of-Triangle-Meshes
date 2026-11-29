#include <algorithm>
#include <vector>

namespace repro {

std::vector<int> select_uniform_seed_faces(int face_count, int seed_count) {
  std::vector<int> seeds;
  if (face_count <= 0 || seed_count <= 0) {
    return seeds;
  }
  seed_count = std::min(seed_count, face_count);
  seeds.reserve(seed_count);
  for (int i = 0; i < seed_count; ++i) {
    const long long idx = (static_cast<long long>(i) * face_count) / seed_count;
    seeds.push_back(static_cast<int>(idx));
  }
  seeds.erase(std::unique(seeds.begin(), seeds.end()), seeds.end());
  return seeds;
}

}  // namespace repro

