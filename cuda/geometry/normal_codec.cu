#include "gpu/device_arrays.h"

#include <algorithm>
#include <cmath>

namespace repro {

namespace {

float sign_not_zero(float value) {
  return value < 0.0f ? -1.0f : 1.0f;
}

}  // namespace

OctahedralNormal encode_octahedral_normal(Vec3f normal, int bits) {
  const float len = std::sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z);
  if (len > 0.0f) {
    normal.x /= len;
    normal.y /= len;
    normal.z /= len;
  }
  const float inv_l1 = 1.0f / std::max(1.0e-20f, std::abs(normal.x) + std::abs(normal.y) + std::abs(normal.z));
  float u = normal.x * inv_l1;
  float v = normal.y * inv_l1;
  if (normal.z < 0.0f) {
    const float old_u = u;
    u = (1.0f - std::abs(v)) * sign_not_zero(old_u);
    v = (1.0f - std::abs(old_u)) * sign_not_zero(v);
  }
  const int max_q = (1 << bits) - 1;
  const auto quantize = [&](float value) {
    const int q = static_cast<int>(std::lround((value * 0.5f + 0.5f) * max_q));
    return std::max(0, std::min(max_q, q));
  };
  return OctahedralNormal{
      quantize(u),
      quantize(v),
  };
}

Vec3f decode_octahedral_normal(OctahedralNormal encoded, int bits) {
  const float max_q = static_cast<float>((1 << bits) - 1);
  float x = static_cast<float>(encoded.u) / max_q * 2.0f - 1.0f;
  float y = static_cast<float>(encoded.v) / max_q * 2.0f - 1.0f;
  float z = 1.0f - std::abs(x) - std::abs(y);
  if (z < 0.0f) {
    const float old_x = x;
    x = (1.0f - std::abs(y)) * sign_not_zero(old_x);
    y = (1.0f - std::abs(old_x)) * sign_not_zero(y);
  }
  const float len = std::sqrt(x * x + y * y + z * z);
  if (len > 0.0f) {
    x /= len;
    y /= len;
    z /= len;
  }
  return Vec3f{x, y, z};
}

}  // namespace repro
