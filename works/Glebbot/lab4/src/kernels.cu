#include "kernels.cuh"

namespace lab4 {
namespace {

int Blocks(int count) { return 1 + (count - 1) / kBlock; }

__global__ void AddBiasKernel(float* values, const float* bias, int channels,
                              int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    values[i] += bias[i % channels];
  }
}

__global__ void SumBiasKernel(const float* values, float* grad, int channels,
                              int batch) {
  const int c = threadIdx.x;
  if (c < channels) {
    float sum = 0.0f;
    for (int i = 0; i < batch; ++i) {
      sum += values[i * channels + c];
    }
    grad[c] = sum;
  }
}

__global__ void LossMapKernel(const float* pred, const float* target,
                              float* squares, float* grad, int count,
                              float grad_scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float delta = pred[i] - target[i];
    squares[i] = delta * delta;
    grad[i] = delta * grad_scale;
  }
}

__global__ void SgdKernel(float* weights, const float* grad, int count,
                          float lr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    weights[i] -= lr * grad[i];
  }
}

__global__ void ReduceKernel(const float* input, float* output, int count,
                             float scale) {
  __shared__ float sums[kBlock];
  const int lane = threadIdx.x;
  const int i = blockIdx.x * blockDim.x + lane;
  sums[lane] = i < count ? input[i] : 0.0f;
  __syncthreads();
  for (int stride = kBlock / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      sums[lane] += sums[lane + stride];
    }
    __syncthreads();
  }
  if (lane == 0) {
    output[blockIdx.x] = sums[0] * scale;
  }
}

}  // namespace

void AddBias(float* values, const float* bias, int channels, int batch,
             cudaStream_t stream) {
  const int count = batch * channels;
  AddBiasKernel<<<Blocks(count), kBlock, 0, stream>>>(values, bias, channels,
                                                      count);
  CudaOk(cudaGetLastError());
}

void SumBias(const float* values, float* grad, int channels, int batch,
             cudaStream_t stream) {
  SumBiasKernel<<<1, 32, 0, stream>>>(values, grad, channels, batch);
  CudaOk(cudaGetLastError());
}

void LossMap(const float* pred, const float* target, float* squares,
             float* grad, int batch, cudaStream_t stream) {
  LossMapKernel<<<Blocks(batch), kBlock, 0, stream>>>(
      pred, target, squares, grad, batch, 2.0f / batch);
  CudaOk(cudaGetLastError());
}

void Sgd(float* weights, const float* grad, int count, float lr,
         cudaStream_t stream) {
  SgdKernel<<<Blocks(count), kBlock, 0, stream>>>(weights, grad, count, lr);
  CudaOk(cudaGetLastError());
}

Reduce::Reduce(int capacity)
    : capacity_(capacity), a_(Blocks(capacity)), b_(Blocks(capacity)) {}

const float* Reduce::Run(const float* input, int count, float scale,
                         cudaStream_t stream) {
  if (count < 1 || count > capacity_) {
    throw std::invalid_argument("invalid reduction size");
  }
  float* dest = a_.Data();
  for (;;) {
    const int nblocks = Blocks(count);
    ReduceKernel<<<nblocks, kBlock, 0, stream>>>(input, dest, count,
                                                 nblocks == 1 ? scale : 1.0f);
    CudaOk(cudaGetLastError());
    if (nblocks == 1) {
      return dest;
    }
    input = dest;
    count = nblocks;
    dest = dest == a_.Data() ? b_.Data() : a_.Data();
  }
}

}  // namespace lab4
