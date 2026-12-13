#pragma once

#include "device.cuh"

namespace lab4 {

inline constexpr int block_size = 256;

void AddBias(float* values, const float* bias, int channels, int batch,
             cudaStream_t stream);
void SumBias(const float* values, float* grad, int channels, int batch,
             cudaStream_t stream);
void LossMap(const float* pred, const float* target, float* squares,
             float* grad, int batch, cudaStream_t stream);
void Sgd(float* weights, const float* grad, int count, float lr,
         cudaStream_t stream);

class Reduce {
 public:
  explicit Reduce(int capacity);
  // The returned scalar is on the device and is overwritten by the next call.
  const float* Run(const float* input, int count, float scale,
                   cudaStream_t stream);

 private:
  int capacity_;
  Buffer a_, b_;
};

}  // namespace lab4
