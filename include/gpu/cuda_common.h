#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace repro {

inline void check_cuda(cudaError_t status, const char* expr, const char* file, int line) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at ") + file + ":" +
                             std::to_string(line) + " for " + expr + ": " +
                             cudaGetErrorString(status));
  }
}

constexpr int kDefaultBlockSize = 256;

}  // namespace repro

#define CHECK_CUDA(expr) ::repro::check_cuda((expr), #expr, __FILE__, __LINE__)

