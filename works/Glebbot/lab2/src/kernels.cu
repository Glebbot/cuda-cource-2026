#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "cuda_check.h"
#include "kernels.h"

namespace {

// Наивное ядро: поток (row, col) считает C[row][col] = sum_i A[row][i] *
// B[i][col]. Соседние по x потоки берут соседние столбцы, поэтому чтение B и
// запись C коалесцированы, а A[row][i] на каждом шаге одно на всю строку блока.
__global__ void MatMulNaiveKernel(const float* a, const float* b, float* c,
                                  int m, int k, int n) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) {
    return;
  }
  float sum = 0.0f;
  for (int i = 0; i < k; ++i) {
    sum += a[static_cast<std::size_t>(row) * k + i] *
           b[static_cast<std::size_t>(i) * n + col];
  }
  c[static_cast<std::size_t>(row) * n + col] = sum;
}

// Tiled-ядро: блок kTile x kTile считает тайл C того же размера. На каждом шаге
// блок вместе загружает тайл A (строки блока) и тайл B (столбцы блока) в shared
// memory, и каждый загруженный элемент используется kTile потоками. Элементы за
// границами матриц заменяются нулями, поэтому неполные тайлы не меняют сумму.
template <int kTile>
__global__ void MatMulTiledKernel(const float* a, const float* b, float* c,
                                  int m, int k, int n) {
  __shared__ float tile_a[kTile][kTile];
  __shared__ float tile_b[kTile][kTile];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * kTile + ty;
  const int col = blockIdx.x * kTile + tx;
  float sum = 0.0f;
  // Потоки за границами C не выходят раньше: они нужны для загрузки тайлов и
  // должны дойти до каждого __syncthreads().
  for (int t = 0; t < k; t += kTile) {
    const int a_col = t + tx;
    const int b_row = t + ty;
    tile_a[ty][tx] = (row < m && a_col < k)
                         ? a[static_cast<std::size_t>(row) * k + a_col]
                         : 0.0f;
    tile_b[ty][tx] = (b_row < k && col < n)
                         ? b[static_cast<std::size_t>(b_row) * n + col]
                         : 0.0f;
    // Тайлы загружены целиком, прежде чем кто-то начнёт их читать.
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kTile; ++i) {
      sum += tile_a[ty][i] * tile_b[i][tx];
    }
    // Все дочитали тайлы, прежде чем следующая итерация их перезапишет.
    __syncthreads();
  }
  if (row < m && col < n) {
    c[static_cast<std::size_t>(row) * n + col] = sum;
  }
}

// Неподдерживаемый размер тайла — ошибка программы: сообщение и код 1.
[[noreturn]] void BadTile(int tile) {
  std::fprintf(stderr, "unsupported tile size: %d\n", tile);
  std::exit(1);
}

// Сетка покрывает C блоками tile x tile: x — столбцы, y — строки.
dim3 GridFor(int m, int n, int tile) {
  return dim3((n + tile - 1) / tile, (m + tile - 1) / tile);
}

}  // namespace

void LaunchMatMulNaive(const float* a, const float* b, float* c, int m, int k,
                       int n, int tile) {
  if (tile < 1 || tile > 32) {
    BadTile(tile);
  }
  if (m == 0 || n == 0) {
    return;
  }
  MatMulNaiveKernel<<<GridFor(m, n, tile), dim3(tile, tile)>>>(a, b, c, m, k,
                                                               n);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchMatMulTiled(const float* a, const float* b, float* c, int m, int k,
                       int n, int tile) {
  if (m == 0 || n == 0) {
    return;
  }
  const dim3 grid = GridFor(m, n, tile);
  const dim3 block(tile, tile);
  switch (tile) {
    case 8:
      MatMulTiledKernel<8><<<grid, block>>>(a, b, c, m, k, n);
      break;
    case 16:
      MatMulTiledKernel<16><<<grid, block>>>(a, b, c, m, k, n);
      break;
    case 32:
      MatMulTiledKernel<32><<<grid, block>>>(a, b, c, m, k, n);
      break;
    default:
      BadTile(tile);
  }
  CUDA_CHECK(cudaGetLastError());
}

cudaFuncAttributes MatMulNaiveAttributes() {
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaFuncGetAttributes(&attr, MatMulNaiveKernel));
  return attr;
}

cudaFuncAttributes MatMulTiledAttributes(int tile) {
  cudaFuncAttributes attr{};
  switch (tile) {
    case 8:
      CUDA_CHECK(cudaFuncGetAttributes(&attr, MatMulTiledKernel<8>));
      break;
    case 16:
      CUDA_CHECK(cudaFuncGetAttributes(&attr, MatMulTiledKernel<16>));
      break;
    case 32:
      CUDA_CHECK(cudaFuncGetAttributes(&attr, MatMulTiledKernel<32>));
      break;
    default:
      BadTile(tile);
  }
  return attr;
}
