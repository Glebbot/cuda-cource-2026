#include <cuda_runtime.h>

#include <cstddef>

#include "ops.h"

namespace {

constexpr int warp_size = 32;
constexpr int row_threads = 256;
constexpr int row_warps = row_threads / warp_size;
constexpr int reduction_slots = row_warps + 1;
constexpr int parameter_rows = 8;
constexpr int loss_warps = 4;
constexpr int class_count = 100;
constexpr int classes_per_lane = (class_count + warp_size - 1) / warp_size;
constexpr float norm_epsilon = 1e-5f;
constexpr unsigned int full_warp_mask = 0xffffffffu;

__device__ float WarpSum(float value) {
  for (int step = warp_size / 2; step > 0; step /= 2) {
    value += __shfl_down_sync(full_warp_mask, value, step);
  }
  return value;
}

__device__ float WarpMax(float value) {
  for (int step = warp_size / 2; step > 0; step /= 2) {
    value = fmaxf(value, __shfl_down_sync(full_warp_mask, value, step));
  }
  return value;
}

// Each call uses its own scratch space, so subsequent reductions cannot
// overwrite a result still being read by another warp.
__device__ float BlockSum(float value, float* warp_sums) {
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  value = WarpSum(value);
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  if (warp == 0) {
    value = lane < row_warps ? warp_sums[lane] : 0.0f;
    value = WarpSum(value);
    if (lane == 0) {
      warp_sums[row_warps] = value;
    }
  }
  __syncthreads();
  return warp_sums[row_warps];
}

__global__ void LayerNormForwardKernel(const float* x, const float* gamma,
                                       const float* beta, float* y,
                                       float* normalized, float* inverse_std,
                                       std::size_t cols) {
  const std::size_t row = blockIdx.x;
  const std::size_t offset = row * cols;
  __shared__ float mean_sums[reduction_slots];
  __shared__ float variance_sums[reduction_slots];

  // Work in coordinates relative to the first value so a large common shift
  // does not round away the residual mean used for centering.
  const float origin = x[offset];
  float sum = 0.0f;
  for (std::size_t col = threadIdx.x; col < cols; col += row_threads) {
    sum += x[offset + col] - origin;
  }
  const float inv_cols = 1.0f / cols;
  const float mean_delta = BlockSum(sum, mean_sums) * inv_cols;
  float squared = 0.0f;
  for (std::size_t col = threadIdx.x; col < cols; col += row_threads) {
    const float centered = (x[offset + col] - origin) - mean_delta;
    squared += centered * centered;
  }
  const float inv_std =
      rsqrtf(BlockSum(squared, variance_sums) * inv_cols + norm_epsilon);
  if (threadIdx.x == 0) {
    inverse_std[row] = inv_std;
  }
  for (std::size_t col = threadIdx.x; col < cols; col += row_threads) {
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
  __shared__ float grad_sums[reduction_slots];
  __shared__ float product_sums[reduction_slots];

  float sum = 0.0f;
  float product = 0.0f;
  for (std::size_t col = threadIdx.x; col < cols; col += row_threads) {
    const float g = dy[offset + col] * gamma[col];
    sum += g;
    product += g * normalized[offset + col];
  }
  const float inv_cols = 1.0f / cols;
  const float mean = BlockSum(sum, grad_sums) * inv_cols;
  const float mean_product = BlockSum(product, product_sums) * inv_cols;
  for (std::size_t col = threadIdx.x; col < cols; col += row_threads) {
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
  const std::size_t col = std::size_t{blockIdx.x} * warp_size + threadIdx.x;
  const int part = threadIdx.y;
  __shared__ float gamma_parts[parameter_rows][warp_size];
  __shared__ float beta_parts[parameter_rows][warp_size];
  float gamma_sum = 0.0f;
  float beta_sum = 0.0f;

  // Each warp reads a contiguous group of columns from a given row.
  if (col < cols) {
    for (std::size_t row = part; row < rows; row += parameter_rows) {
      const std::size_t i = row * cols + col;
      gamma_sum += dy[i] * normalized[i];
      beta_sum += dy[i];
    }
  }
  gamma_parts[part][threadIdx.x] = gamma_sum;
  beta_parts[part][threadIdx.x] = beta_sum;
  __syncthreads();

  if (part == 0 && col < cols) {
    for (int other = 1; other < parameter_rows; ++other) {
      gamma_sum += gamma_parts[other][threadIdx.x];
      beta_sum += beta_parts[other][threadIdx.x];
    }
    dgamma[col] = gamma_sum;
    dbeta[col] = beta_sum;
  }
}

__device__ float CrossEntropyRowMax(const float* logits, int lane) {
  float maximum = logits[lane];
  for (int item = 1; item < classes_per_lane; ++item) {
    const int col = lane + item * warp_size;
    if (col < class_count) {
      maximum = fmaxf(maximum, logits[col]);
    }
  }
  return __shfl_sync(full_warp_mask, WarpMax(maximum), 0);
}

__device__ void StoreCrossEntropyGradient(
    float* dlogits, const float (&weights)[classes_per_lane], float sum,
    int rows, int lane, int label) {
  const float inv_sum = 1.0f / sum;
  const float inv_rows = 1.0f / rows;
  for (int item = 0; item < classes_per_lane; ++item) {
    const int col = lane + item * warp_size;
    if (col < class_count) {
      const float target = col == label ? 1.0f : 0.0f;
      dlogits[col] = (weights[item] * inv_sum - target) * inv_rows;
    }
  }
}

__global__ void CrossEntropyKernel(const float* logits, const int* labels,
                                   float* losses, float* dlogits, int rows) {
  const std::size_t row = std::size_t{blockIdx.x} * loss_warps + threadIdx.y;
  if (row >= static_cast<std::size_t>(rows)) {
    return;
  }
  const int lane = threadIdx.x;
  const std::size_t offset = row * class_count;
  const int label = labels[row];
  const float maximum = CrossEntropyRowMax(logits + offset, lane);

  float weights[classes_per_lane];
  float sum = 0.0f;
  for (int item = 0; item < classes_per_lane; ++item) {
    const int col = lane + item * warp_size;
    weights[item] =
        col < class_count ? expf(logits[offset + col] - maximum) : 0.0f;
    sum += weights[item];
  }
  sum = __shfl_sync(full_warp_mask, WarpSum(sum), 0);
  if (lane == 0) {
    losses[row] = (maximum - logits[offset + label]) + logf(sum);
  }
  if (dlogits != nullptr) {
    StoreCrossEntropyGradient(dlogits + offset, weights, sum, rows, lane,
                              label);
  }
}

}  // namespace

void LayerNormForward(const float* x, const float* gamma, const float* beta,
                      float* y, float* normalized, float* inverse_std, int rows,
                      int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  LayerNormForwardKernel<<<rows, row_threads>>>(x, gamma, beta, y, normalized,
                                                inverse_std, cols);
}

void LayerNormBackward(const float* dy, const float* normalized,
                       const float* inverse_std, const float* gamma, float* dx,
                       float* dgamma, float* dbeta, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  LayerNormInputGradientKernel<<<rows, row_threads>>>(
      dy, normalized, inverse_std, gamma, dx, cols);
  const int blocks = 1 + (cols - 1) / warp_size;
  const dim3 threads(warp_size, parameter_rows);
  LayerNormParameterGradientKernel<<<blocks, threads>>>(dy, normalized, dgamma,
                                                        dbeta, rows, cols);
}

void CrossEntropy(const float* logits, const int* labels, float* losses,
                  float* dlogits, int rows) {
  if (rows <= 0) {
    return;
  }
  const int blocks = 1 + (rows - 1) / loss_warps;
  const dim3 threads(warp_size, loss_warps);
  CrossEntropyKernel<<<blocks, threads>>>(logits, labels, losses, dlogits,
                                          rows);
}
