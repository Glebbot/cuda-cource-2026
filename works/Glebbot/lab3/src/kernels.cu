#include <cmath>
#include <cstddef>

#include "cuda_check.h"
#include "kernels.h"

namespace {

__device__ unsigned char SobelAt(const unsigned char* top,
                                 const unsigned char* middle,
                                 const unsigned char* bottom) {
  const int left = top[0] + 2 * middle[0] + bottom[0];
  const int right = top[2] + 2 * middle[2] + bottom[2];
  const int gx = right - left;
  const int gy =
      (bottom[0] + 2 * bottom[1] + bottom[2]) - (top[0] + 2 * top[1] + top[2]);
  const int rounded = sqrtf(gx * gx + gy * gy) + 0.5F;
  return rounded < 255 ? rounded : 255;
}

__device__ bool IsBorder(unsigned x, unsigned y, unsigned width,
                         unsigned height) {
  return x == 0 || y == 0 || x == width - 1 || y == height - 1;
}

__global__ void SobelGlobal(const unsigned char* input, unsigned char* output,
                            unsigned width, unsigned height,
                            unsigned first_row) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned y = first_row + blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t row = y;
  const std::size_t index = row * width + x;
  if (IsBorder(x, y, width, height)) {
    output[index] = 0;
    return;
  }
  const auto* middle = input + index - 1;
  output[index] = SobelAt(middle - width, middle, middle + width);
}

#if defined(LAB3_BASELINE_TILE)
__device__ void LoadTile(const unsigned char* input, unsigned char* tile,
                         unsigned width, unsigned height, unsigned base_y,
                         unsigned pitch) {
  const unsigned base_x = blockIdx.x * blockDim.x;
  const unsigned thread = threadIdx.y * blockDim.x + threadIdx.x;
  const unsigned stride = blockDim.x * blockDim.y;
  const unsigned count = pitch * (blockDim.y + 2);
  for (unsigned i = thread; i < count; i += stride) {
    // Unsigned wraparound on the top/left halo is rejected by the bounds
    // checks.
    const unsigned x = base_x + i % pitch - 1;
    const unsigned y = base_y + i / pitch - 1;
    const std::size_t row = y;
    tile[i] = x < width && y < height ? input[row * width + x] : 0;
  }
}
#else
__device__ unsigned char ReadPixel(const unsigned char* input, unsigned width,
                                   unsigned height, unsigned x, unsigned y) {
  const std::size_t row = y;
  return x < width && y < height ? input[row * width + x] : 0;
}

__device__ void LoadTileRow(const unsigned char* input, unsigned char* row,
                            unsigned width, unsigned height, unsigned x,
                            unsigned y) {
  const unsigned tx = threadIdx.x;
  row[tx + 1] = ReadPixel(input, width, height, x, y);
  if (tx == 0) {
    row[0] = ReadPixel(input, width, height, x - 1, y);
  }
  if (tx == blockDim.x - 1) {
    row[tx + 2] = ReadPixel(input, width, height, x + 1, y);
  }
}

__device__ void LoadTile(const unsigned char* input, unsigned char* tile,
                         unsigned width, unsigned height, unsigned base_y,
                         unsigned pitch) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned ty = threadIdx.y;
  const unsigned y = base_y + ty;
  LoadTileRow(input, tile + (ty + 1) * pitch, width, height, x, y);
  // The end threads of these same rows also fill the four halo corners.
  if (ty == 0) {
    LoadTileRow(input, tile, width, height, x, y - 1);
  }
  if (ty == blockDim.y - 1) {
    LoadTileRow(input, tile + (ty + 2) * pitch, width, height, x, y + 1);
  }
}
#endif

__global__ void SobelShared(const unsigned char* input, unsigned char* output,
                            unsigned width, unsigned height,
                            unsigned first_row) {
  extern __shared__ unsigned char tile[];
  const unsigned pitch = blockDim.x + 2;
  const unsigned base_y = first_row + blockIdx.y * blockDim.y;
  LoadTile(input, tile, width, height, base_y, pitch);
  __syncthreads();

  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned y = base_y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const std::size_t row = y;
  const std::size_t index = row * width + x;
  if (IsBorder(x, y, width, height)) {
    output[index] = 0;
    return;
  }
  const auto* top = tile + threadIdx.y * pitch + threadIdx.x;
  output[index] = SobelAt(top, top + pitch, top + 2 * pitch);
}

unsigned CeilDiv(unsigned value, unsigned divisor) {
  return 1 + (value - 1) / divisor;
}

}  // namespace

void LaunchSobel(const unsigned char* input, unsigned char* output, int width,
                 int height, dim3 block, SobelMode mode) {
  constexpr unsigned max_grid_y = 65535;
  const unsigned step = max_grid_y * block.y;
  const unsigned rows = height;
  const unsigned cols = width;
  const std::size_t tile_bytes = (block.x + 2) * (block.y + 2);
  // CUDA limits grid.y; split exceptionally tall images into bands of whole
  // blocks.
  for (unsigned row = 0; row < rows; row += step) {
    const unsigned grid_y = CeilDiv(rows - row, block.y);
    const dim3 grid(CeilDiv(cols, block.x),
                    grid_y < max_grid_y ? grid_y : max_grid_y);
    if (mode == SobelMode::kShared) {
      SobelShared<<<grid, block, tile_bytes>>>(input, output, cols, rows, row);
    } else {
      SobelGlobal<<<grid, block>>>(input, output, cols, rows, row);
    }
    CUDA_CHECK(cudaGetLastError());
  }
}
