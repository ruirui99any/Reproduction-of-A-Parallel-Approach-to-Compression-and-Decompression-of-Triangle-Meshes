#pragma once

#include "mesh/mesh_types.h"

namespace repro {

inline Vec3i parallelogram_predict(const Vec3i& a, const Vec3i& b, const Vec3i& c) {
  return Vec3i{a.x + c.x - b.x, a.y + c.y - b.y, a.z + c.z - b.z};
}

inline Vec3i residual(const Vec3i& actual, const Vec3i& predicted) {
  return Vec3i{actual.x - predicted.x, actual.y - predicted.y, actual.z - predicted.z};
}

}  // namespace repro

