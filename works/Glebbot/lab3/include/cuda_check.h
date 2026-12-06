#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

inline void CheckCuda(cudaError_t status, const char* call, const char* file,
                      int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error in %s at %s:%d: %s\n", call, file, line,
                 cudaGetErrorString(status));
    std::exit(1);
  }
}

#define CUDA_CHECK(call) CheckCuda((call), #call, __FILE__, __LINE__)
