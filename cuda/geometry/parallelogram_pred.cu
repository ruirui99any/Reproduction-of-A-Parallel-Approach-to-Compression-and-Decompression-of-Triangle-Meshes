#include "gpu/device_arrays.h"

namespace repro {

Vec3i quantized_parallelogram_prediction(const Vec3u& v_start,
                                         const Vec3u& v_end,
                                         const Vec3u& v_prev) {
  return Vec3i{
      static_cast<int>(v_start.x) + static_cast<int>(v_end.x) - static_cast<int>(v_prev.x),
      static_cast<int>(v_start.y) + static_cast<int>(v_end.y) - static_cast<int>(v_prev.y),
      static_cast<int>(v_start.z) + static_cast<int>(v_end.z) - static_cast<int>(v_prev.z),
  };
}

Vec3i quantized_prediction_residual(const Vec3u& actual,
                                    const Vec3u& v_start,
                                    const Vec3u& v_end,
                                    const Vec3u& v_prev) {
  const Vec3i predicted = quantized_parallelogram_prediction(v_start, v_end, v_prev);
  return Vec3i{
      static_cast<int>(actual.x) - predicted.x,
      static_cast<int>(actual.y) - predicted.y,
      static_cast<int>(actual.z) - predicted.z,
  };
}

}  // namespace repro
