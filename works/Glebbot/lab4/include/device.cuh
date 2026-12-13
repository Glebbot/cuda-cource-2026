#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

#ifdef LAB4_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace lab4 {

inline void CudaOk(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

class Stream {
 public:
  Stream() {
    CudaOk(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  }
  ~Stream() { cudaStreamDestroy(stream_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  operator cudaStream_t() const { return stream_; }

 private:
  cudaStream_t stream_{};
};

class Buffer {
 public:
  explicit Buffer(std::size_t count) {
    CudaOk(cudaMalloc(&data_, count * sizeof(float)));
  }
  ~Buffer() { cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  float* Data() const { return data_; }

 private:
  float* data_{};
};

class Range {
 public:
  explicit Range(const char* name) {
#ifdef LAB4_NVTX
    nvtxRangePushA(name);
#else
    (void)name;
#endif
  }
  ~Range() {
#ifdef LAB4_NVTX
    nvtxRangePop();
#endif
  }
  Range(const Range&) = delete;
  Range& operator=(const Range&) = delete;
};

inline void CopyToDevice(float* dst, const float* src, std::size_t count,
                         cudaStream_t stream) {
  const Range range("H2D");
  CudaOk(cudaMemcpyAsync(dst, src, count * sizeof(float),
                         cudaMemcpyHostToDevice, stream));
  CudaOk(cudaStreamSynchronize(stream));
}

inline void CopyToHost(float* dst, const float* src, std::size_t count,
                       cudaStream_t stream) {
  const Range range("D2H");
  CudaOk(cudaMemcpyAsync(dst, src, count * sizeof(float),
                         cudaMemcpyDeviceToHost, stream));
  CudaOk(cudaStreamSynchronize(stream));
}

}  // namespace lab4
