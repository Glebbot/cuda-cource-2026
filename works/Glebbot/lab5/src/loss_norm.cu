#include <cuda_runtime.h>

#include <cstddef>

#include "ops.h"

namespace {

constexpr int kWarpSize = 32;
constexpr int kRowThreads = 256;
constexpr int kRowWarps = kRowThreads / kWarpSize;
constexpr int kReductionSlots = kRowWarps + 1;
constexpr int kParameterRows = 8;
constexpr int kLossWarps = 4;
constexpr int kClasses = 100;
constexpr int kClassesPerLane = (kClasses + kWarpSize - 1) / kWarpSize;
constexpr float kEpsilon = 1e-5f;
constexpr unsigned int kFullWarp = 0xffffffffu;

__device__ float WarpSum(float value) {
  for (int step = kWarpSize / 2; step > 0; step /= 2) {
    value += __shfl_down_sync(kFullWarp, value, step);
  }
  return value;
}

__device__ float WarpMax(float value) {
  for (int step = kWarpSize / 2; step > 0; step /= 2) {
    value = fmaxf(value, __shfl_down_sync(kFullWarp, value, step));
  }
  return value;
}

// Each call uses its own scratch space, so subsequent reductions cannot
// overwrite a result still being read by another warp.
__device__ float BlockSum(float value, float* warp_sums) {
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  value = WarpSum(value);
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    value = lane < kRowWarps ? warp_sums[lane] : 0.0f;
    value = WarpSum(value);
    if (lane == 0) {
      warp_sums[kRowWarps] = value;
    }
  }
  __syncthreads();
  return warp_sums[kRowWarps];
}

__global__ void LayerNormForwardKernel(const float* x, const float* gamma,
                                       const float* beta, float* y,
                                       float* normalized, float* inverse_std,
                                       std::size_t cols) {
  const std::size_t row = blockIdx.x;
  const std::size_t offset = row * cols;
  __shared__ float mean_sums[kReductionSlots];
  __shared__ float variance_sums[kReductionSlots];

  // Work in coordinates relative to the first value so a large common shift
  // does not round away the residual mean used for centering.
  const float origin = x[offset];
  float sum = 0.0f;
  for (std::size_t col = threadIdx.x; col < cols; col += kRowThreads) {
    sum += x[offset + col] - origin;
  }
  const float inv_cols = 1.0f / cols;
  const float mean_delta = BlockSum(sum, mean_sums) * inv_cols;
  float squared = 0.0f;
  for (std::size_t col = threadIdx.x; col < cols; col += kRowThreads) {
    const float centered = (x[offset + col] - origin) - mean_delta;
    squared += centered * centered;
  }
  const float inv_std =
      rsqrtf(BlockSum(squared, variance_sums) * inv_cols + kEpsilon);
  if (threadIdx.x == 0) {
    inverse_std[row] = inv_std;
  }
  for (std::size_t col = threadIdx.x; col < cols; col += kRowThreads) {
    const float xhat = ((x[offset + col] - origin) - mean_delta) * inv_std;
    normalized[offset + col] = xhat;
    y[offset + col] = gamma[col] * xhat + beta[col];
  }
}

__global__ void LayerNormInputGradientKernel(const float* dy,
                                             const float* normalized,
                                             const float* inverse_std,
                                             const float* gamma, float* dx,
                                             std::size_t cols) {
  const std::size_t row = blockIdx.x;
  const std::size_t offset = row * cols;
  __shared__ float grad_sums[kReductionSlots];
  __shared__ float product_sums[kReductionSlots];

  float sum = 0.0f;
  float product = 0.0f;
  for (std::size_t col = threadIdx.x; col < cols; col += kRowThreads) {
    const float g = dy[offset + col] * gamma[col];
    sum += g;
    product += g * normalized[offset + col];
  }
  const float inv_cols = 1.0f / cols;
  const float mean = BlockSum(sum, grad_sums) * inv_cols;
  const float mean_product = BlockSum(product, product_sums) * inv_cols;
  for (std::size_t col = threadIdx.x; col < cols; col += kRowThreads) {
    const float g = dy[offset + col] * gamma[col];
    dx[offset + col] =
        inverse_std[row] * (g - mean - normalized[offset + col] * mean_product);
  }
}

__global__ void LayerNormParameterGradientKernel(const float* dy,
                                                 const float* normalized,
                                                 float* dgamma, float* dbeta,
                                                 std::size_t rows,
                                                 std::size_t cols) {
  const std::size_t col = std::size_t{blockIdx.x} * kWarpSize + threadIdx.x;
  const int part = threadIdx.y;
  __shared__ float gamma_parts[kParameterRows][kWarpSize];
  __shared__ float beta_parts[kParameterRows][kWarpSize];
  float gamma_sum = 0.0f;
  float beta_sum = 0.0f;

  // Each warp reads a contiguous group of columns from a given row.
  if (col < cols) {
    for (std::size_t row = part; row < rows; row += kParameterRows) {
      const std::size_t i = row * cols + col;
      gamma_sum += dy[i] * normalized[i];
      beta_sum += dy[i];
    }
  }
  gamma_parts[part][threadIdx.x] = gamma_sum;
  beta_parts[part][threadIdx.x] = beta_sum;
  __syncthreads();

  if (part == 0 && col < cols) {
    for (int other = 1; other < kParameterRows; ++other) {
      gamma_sum += gamma_parts[other][threadIdx.x];
      beta_sum += beta_parts[other][threadIdx.x];
    }
    dgamma[col] = gamma_sum;
    dbeta[col] = beta_sum;
  }
}

__global__ void CrossEntropyKernel(const float* logits, const int* labels,
                                   float* losses, float* dlogits, int rows) {
  const std::size_t row = std::size_t{blockIdx.x} * kLossWarps + threadIdx.y;
  if (row >= static_cast<std::size_t>(rows)) {
    return;
  }
  const int lane = threadIdx.x;
  const std::size_t offset = row * kClasses;
  const int label = labels[row];
  float maximum = logits[offset + lane];
  for (int item = 1; item < kClassesPerLane; ++item) {
    const int col = lane + item * kWarpSize;
    if (col < kClasses) {
      maximum = fmaxf(maximum, logits[offset + col]);
    }
  }
  maximum = __shfl_sync(kFullWarp, WarpMax(maximum), 0);

  float weights[kClassesPerLane];
  float sum = 0.0f;
  for (int item = 0; item < kClassesPerLane; ++item) {
    const int col = lane + item * kWarpSize;
    weights[item] =
        col < kClasses ? expf(logits[offset + col] - maximum) : 0.0f;
    sum += weights[item];
  }
  sum = __shfl_sync(kFullWarp, WarpSum(sum), 0);
  if (lane == 0) {
    losses[row] = (maximum - logits[offset + label]) + logf(sum);
  }
  if (dlogits != nullptr) {
    const float inv_sum = 1.0f / sum;
    const float inv_rows = 1.0f / rows;
    for (int item = 0; item < kClassesPerLane; ++item) {
      const int col = lane + item * kWarpSize;
      if (col < kClasses) {
        const float target = col == label ? 1.0f : 0.0f;
        dlogits[offset + col] = (weights[item] * inv_sum - target) * inv_rows;
      }
    }
  }
}

}  // namespace

void LayerNormForward(const float* x, const float* gamma, const float* beta,
                      float* y, float* normalized, float* inverse_std, int rows,
                      int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  LayerNormForwardKernel<<<rows, kRowThreads>>>(x, gamma, beta, y, normalized,
                                                inverse_std, cols);
}

void LayerNormBackward(const float* dy, const float* normalized,
                       const float* inverse_std, const float* gamma, float* dx,
                       float* dgamma, float* dbeta, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  LayerNormInputGradientKernel<<<rows, kRowThreads>>>(
      dy, normalized, inverse_std, gamma, dx, cols);
  const int blocks = 1 + (cols - 1) / kWarpSize;
  const dim3 threads(kWarpSize, kParameterRows);
  LayerNormParameterGradientKernel<<<blocks, threads>>>(dy, normalized, dgamma,
                                                        dbeta, rows, cols);
}

void CrossEntropy(const float* logits, const int* labels, float* losses,
                  float* dlogits, int rows) {
  if (rows <= 0) {
    return;
  }
  const int blocks = 1 + (rows - 1) / kLossWarps;
  const dim3 threads(kWarpSize, kLossWarps);
  CrossEntropyKernel<<<blocks, threads>>>(logits, labels, losses, dlogits,
                                          rows);
}
