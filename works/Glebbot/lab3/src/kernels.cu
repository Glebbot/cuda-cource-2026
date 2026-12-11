#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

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

__device__ unsigned char ReadPixel(const unsigned char* input, unsigned width,
                                   unsigned height, unsigned x, unsigned y) {
  const std::size_t row = y;
  return x < width && y < height ? input[row * width + x] : 0;
}

constexpr unsigned tile_width = 32;
constexpr unsigned block_height = 8;
constexpr unsigned packed_pixels = 4;
constexpr unsigned packed_tile_width = tile_width * packed_pixels;

struct alignas(packed_pixels) PixelGroup {
  unsigned char pixels[packed_pixels];
};

__device__ PixelGroup LoadGroup(const unsigned char* row, unsigned remaining) {
  PixelGroup group{};
  if (remaining >= packed_pixels &&
      reinterpret_cast<std::uintptr_t>(row) % packed_pixels == 0) {
    memcpy(&group, __builtin_assume_aligned(row, packed_pixels), sizeof(group));
  } else {
    for (unsigned i = 0; i < packed_pixels && i < remaining; ++i) {
      group.pixels[i] = row[i];
    }
  }
  return group;
}

__device__ void StoreGroup(unsigned char* row, unsigned remaining,
                           const PixelGroup& group) {
  if (remaining >= packed_pixels &&
      reinterpret_cast<std::uintptr_t>(row) % packed_pixels == 0) {
    memcpy(__builtin_assume_aligned(row, packed_pixels), &group, sizeof(group));
  } else {
    for (unsigned i = 0; i < packed_pixels && i < remaining; ++i) {
      row[i] = group.pixels[i];
    }
  }
}

struct PackedWindowRow {
  unsigned char pixels[packed_pixels + 2];
};

__device__ PackedWindowRow LoadPackedWindow(const PixelGroup* center) {
  const auto group = center[0];
  return {{center[-1].pixels[packed_pixels - 1], group.pixels[0],
           group.pixels[1], group.pixels[2], group.pixels[3],
           center[1].pixels[0]}};
}

constexpr unsigned packed_pitch = tile_width + 2;
constexpr unsigned packed_tile_height = block_height + 2;

__device__ void LoadPackedTile(const unsigned char* input,
                               PixelGroup (*tile)[packed_pitch], unsigned width,
                               unsigned height, unsigned base_x,
                               unsigned base_y) {
  const unsigned x = base_x + threadIdx.x * packed_pixels;
  const unsigned c = threadIdx.x + 1;

  for (unsigned r = threadIdx.y; r < packed_tile_height; r += block_height) {
    const unsigned y = base_y + r - 1;
    const std::size_t row = y;
    tile[r][c] = x < width && y < height
                     ? LoadGroup(input + row * width + x, width - x)
                     : PixelGroup{};
  }
  // Only the byte next to the body is used in each side halo group.
  if (threadIdx.y == 0 && threadIdx.x < 2 * packed_tile_height) {
    const unsigned r = threadIdx.x / 2;
    const unsigned y = base_y + r - 1;
    if (threadIdx.x % 2 == 0) {
      tile[r][0].pixels[packed_pixels - 1] =
          ReadPixel(input, width, height, base_x - 1, y);
    } else {
      tile[r][packed_pitch - 1].pixels[0] =
          ReadPixel(input, width, height, base_x + packed_tile_width, y);
    }
  }
}

__global__ void SobelSharedPacked(const unsigned char* input,
                                  unsigned char* output, unsigned width,
                                  unsigned height, unsigned first_row) {
  __shared__ PixelGroup tile[packed_tile_height][packed_pitch];
  const unsigned base_x = blockIdx.x * packed_tile_width;
  const unsigned base_y = first_row + blockIdx.y * block_height;
  LoadPackedTile(input, tile, width, height, base_x, base_y);
  __syncthreads();

  const unsigned x = base_x + threadIdx.x * packed_pixels;
  const unsigned y = base_y + threadIdx.y;
  const unsigned c = threadIdx.x + 1;
  if (x >= width || y >= height) {
    return;
  }
  const auto top = LoadPackedWindow(&tile[threadIdx.y][c]);
  const auto middle = LoadPackedWindow(&tile[threadIdx.y + 1][c]);
  const auto bottom = LoadPackedWindow(&tile[threadIdx.y + 2][c]);
  PixelGroup result{};
  for (unsigned i = 0; i < packed_pixels; ++i) {
    const unsigned column = x + i;
    if (column < width && !IsBorder(column, y, width, height)) {
      result.pixels[i] =
          SobelAt(top.pixels + i, middle.pixels + i, bottom.pixels + i);
    }
  }
  const std::size_t row = y;
  StoreGroup(output + row * width + x, width - x, result);
}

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

void LaunchBands(const unsigned char* input, unsigned char* output,
                 unsigned width, unsigned height, dim3 block, SobelMode mode,
                 bool packed) {
  constexpr unsigned max_grid_y = 65535;
  const unsigned block_columns = packed ? packed_tile_width : block.x;
  for (unsigned row = 0; row < height;) {
    const unsigned remaining = CeilDiv(height - row, block.y);
    const dim3 grid(CeilDiv(width, block_columns),
                    remaining < max_grid_y ? remaining : max_grid_y);
    if (packed) {
      SobelSharedPacked<<<grid, block>>>(input, output, width, height, row);
    } else if (mode == SobelMode::kShared) {
      const std::size_t tile_bytes = (block.x + 2) * (block.y + 2);
      SobelShared<<<grid, block, tile_bytes>>>(input, output, width, height,
                                               row);
    } else {
      SobelGlobal<<<grid, block>>>(input, output, width, height, row);
    }
    CUDA_CHECK(cudaGetLastError());
    if (grid.y == remaining) {
      break;
    }
    row += grid.y * block.y;
  }
}

}  // namespace

void LaunchSobel(const unsigned char* input, unsigned char* output, int width,
                 int height, dim3 block, SobelMode mode) {
#ifdef LAB3_BASELINE_TILE
  constexpr bool packed = false;
#else
  const bool packed = mode == SobelMode::kShared && block.x == tile_width &&
                      block.y == block_height && block.z == 1;
#endif
  LaunchBands(input, output, width, height, block, mode, packed);
}
