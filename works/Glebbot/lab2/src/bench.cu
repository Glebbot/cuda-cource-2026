// Замеры для отчёта: naive и tiled с разными тайлами, cuBLAS SGEMM, передачи
// CPU<->GPU и эксперимент с bank conflicts. Не входит в сдачу: CI собирает
// только submission. Печатает таблицы Markdown в stdout.
//
// Запуск: ./build/bench

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "cuda_check.h"
#include "kernels.h"

// Ошибка cuBLAS — ошибка выполнения: сообщение в stderr и код возврата 1.
#define CUBLAS_CHECK(call)                                             \
  do {                                                                 \
    cublasStatus_t status = (call);                                    \
    if (status != CUBLAS_STATUS_SUCCESS) {                             \
      std::fprintf(stderr, "cuBLAS error in %s at %s:%d: %s\n", #call, \
                   __FILE__, __LINE__, cublasGetStatusString(status)); \
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

namespace {

constexpr int kWarmup = 2;
constexpr int kRepeats = 10;
constexpr unsigned kSeed = 2026;
// Тайл эксперимента с bank conflicts: строка shared memory = 32 банка.
constexpr int kBankTile = 32;

struct Size {
  int m;
  int k;
  int n;
};

// Квадратные, прямоугольный из задания и прямоугольный с неполными тайлами.
constexpr Size kSizes[] = {{127, 65, 257},     {512, 512, 512},
                           {1024, 1024, 1024}, {2048, 2048, 2048},
                           {4096, 4096, 4096}, {1000, 1500, 2000}};
constexpr Size kBankSize = {2048, 2048, 2048};

struct Stats {
  double median;
  double min;
  double max;
};

// Матрицы A, B и C на устройстве.
struct DeviceMatrices {
  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
};

Stats Summarize(std::vector<double> times) {
  std::sort(times.begin(), times.end());
  return {times[times.size() / 2], times.front(), times.back()};
}

// Время на GPU по cudaEvent: прогрев, затем kRepeats замеров. launch может
// запускать ядро или синхронное копирование.
template <typename Launch>
Stats TimeGpu(Launch launch) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  for (int i = 0; i < kWarmup; ++i) {
    launch();
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> times;
  for (int i = 0; i < kRepeats; ++i) {
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return Summarize(times);
}

std::vector<float> RandomMatrix(std::size_t count, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> matrix(count);
  for (float& value : matrix) {
    value = dist(rng);
  }
  return matrix;
}

std::size_t Count(int rows, int cols) {
  return static_cast<std::size_t>(rows) * cols;
}

std::size_t Bytes(int rows, int cols) {
  return Count(rows, cols) * sizeof(float);
}

DeviceMatrices Allocate(Size s) {
  DeviceMatrices d;
  CUDA_CHECK(cudaMalloc(&d.a, Bytes(s.m, s.k)));
  CUDA_CHECK(cudaMalloc(&d.b, Bytes(s.k, s.n)));
  CUDA_CHECK(cudaMalloc(&d.c, Bytes(s.m, s.n)));
  return d;
}

void Free(DeviceMatrices d) {
  CUDA_CHECK(cudaFree(d.a));
  CUDA_CHECK(cudaFree(d.b));
  CUDA_CHECK(cudaFree(d.c));
}

// Случайные A и B на устройстве (seed kSeed).
DeviceMatrices Upload(Size s) {
  std::mt19937 rng(kSeed);
  const std::vector<float> a = RandomMatrix(Count(s.m, s.k), rng);
  const std::vector<float> b = RandomMatrix(Count(s.k, s.n), rng);
  DeviceMatrices d = Allocate(s);
  CUDA_CHECK(cudaMemcpy(d.a, a.data(), a.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d.b, b.data(), b.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  return d;
}

double Gflops(Size s, double ms) {
  return 2.0 * s.m * s.k * s.n / (ms * 1e-3) / 1e9;
}

std::string Range(Stats st) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.3f [%.3f–%.3f]", st.median, st.min,
                st.max);
  return buf;
}

std::string BlockName(int tile) {
  return std::to_string(tile) + "×" + std::to_string(tile);
}

void PrintRow(const char* variant, const std::string& config, Stats st,
              Size s) {
  std::printf("| %s | %s | %s | %.0f |\n", variant, config.c_str(),
              Range(st).c_str(), Gflops(s, st.median));
}

// cuBLAS хранит матрицы по столбцам. Матрица по строкам — это транспонированная
// по столбцам, поэтому row-major C = A * B считается как col-major
// C^T = B^T * A^T: аргументы B и A меняются местами, ведущие размерности n и k.
void CublasMatMul(cublasHandle_t handle, const DeviceMatrices& d, Size s) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, s.n, s.m, s.k,
                           &alpha, d.b, s.n, d.a, s.k, &beta, d.c, s.n));
}

void BenchSize(cublasHandle_t handle, Size s) {
  std::printf("\n### %d×%d × %d×%d\n\n", s.m, s.k, s.k, s.n);
  std::printf("| Вариант | Блок | Время ядра, мс [мин–макс] | GFLOP/s |\n");
  std::printf("|---|---|---|---|\n");
  const DeviceMatrices d = Upload(s);
  for (int tile : kTileSizes) {
    const Stats st =
        TimeGpu([&] { LaunchMatMulNaive(d.a, d.b, d.c, s.m, s.k, s.n, tile); });
    PrintRow("naive", BlockName(tile), st, s);
  }
  for (int tile : kTileSizes) {
    const Stats st =
        TimeGpu([&] { LaunchMatMulTiled(d.a, d.b, d.c, s.m, s.k, s.n, tile); });
    PrintRow("tiled", BlockName(tile), st, s);
  }
  const Stats cublas = TimeGpu([&] { CublasMatMul(handle, d, s); });
  PrintRow("cuBLAS SGEMM", "—", cublas, s);
  Free(d);
}

// Выделение памяти по std::chrono (cudaMalloc синхронен для хоста), H2D и D2H
// по cudaEvent из обычной (pageable) памяти хоста.
void BenchTransfers(Size s) {
  std::vector<double> alloc_times;
  for (int i = 0; i < kRepeats; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    const DeviceMatrices d = Allocate(s);
    const auto t1 = std::chrono::steady_clock::now();
    alloc_times.push_back(
        std::chrono::duration<double, std::milli>(t1 - t0).count());
    Free(d);
  }
  const std::vector<float> a(Count(s.m, s.k), 1.0f);
  const std::vector<float> b(Count(s.k, s.n), 1.0f);
  std::vector<float> c(Count(s.m, s.n));
  const DeviceMatrices d = Allocate(s);
  const Stats h2d = TimeGpu([&] {
    CUDA_CHECK(cudaMemcpy(d.a, a.data(), a.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.b, b.data(), b.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
  });
  const Stats d2h = TimeGpu([&] {
    CUDA_CHECK(cudaMemcpy(c.data(), d.c, c.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
  });
  Free(d);
  std::printf("| %d×%d × %d×%d | %s | %s | %s |\n", s.m, s.k, s.k, s.n,
              Range(Summarize(alloc_times)).c_str(), Range(h2d).c_str(),
              Range(d2h).c_str());
}

void PrintTransfers() {
  std::printf(
      "\n### Выделение памяти и передачи (не входят во время ядер)\n\n");
  std::printf("| Размер | cudaMalloc A+B+C, мс | H2D A+B, мс | D2H C, мс |\n");
  std::printf("|---|---|---|---|\n");
  for (Size s : kSizes) {
    BenchTransfers(s);
  }
}

void PrintResourceRow(const char* name, int tile, cudaFuncAttributes attr) {
  std::printf("| %s | %d×%d | %d | %zu |\n", name, tile, tile, attr.numRegs,
              attr.sharedSizeBytes);
}

void PrintResources() {
  std::printf("\n### Ресурсы ядер\n\n");
  std::printf("| Ядро | Блок | Регистров на поток | Shared memory, байт |\n");
  std::printf("|---|---|---|---|\n");
  for (int tile : kTileSizes) {
    PrintResourceRow("naive", tile, MatMulNaiveAttributes());
  }
  for (int tile : kTileSizes) {
    PrintResourceRow("tiled", tile, MatMulTiledAttributes(tile));
  }
}

// max|C_tiled - C_cublas| и max|C_cublas| на прямоугольном размере: проверка,
// что cuBLAS и свои ядра считают одно и то же.
void CrossCheck(cublasHandle_t handle, Size s) {
  const DeviceMatrices d = Upload(s);
  std::vector<float> mine(Count(s.m, s.n));
  std::vector<float> ref(mine.size());
  LaunchMatMulTiled(d.a, d.b, d.c, s.m, s.k, s.n, kDefaultTile);
  CUDA_CHECK(cudaMemcpy(mine.data(), d.c, mine.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  CublasMatMul(handle, d, s);
  CUDA_CHECK(cudaMemcpy(ref.data(), d.c, ref.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  Free(d);
  double max_diff = 0.0;
  double max_ref = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    max_diff =
        std::max(max_diff, std::fabs(static_cast<double>(mine[i]) - ref[i]));
    max_ref = std::max(max_ref, std::fabs(static_cast<double>(ref[i])));
  }
  std::printf(
      "\ncross-check tiled vs cuBLAS on %d×%d × %d×%d: "
      "max|diff| = %.3e, max|C| = %.3e\n",
      s.m, s.k, s.k, s.n, max_diff, max_ref);
}

// Эксперимент с bank conflicts. Тайл 32×32, строка тайла = 32 банка по 4 байта:
// элемент [r][c] массива с шириной строки W лежит в банке (r * W + c) % 32.
// kTransposedB: тайл B хранится транспонированным, tile_b[col][i]. Тогда потоки
// варпа (разные tx, одинаковый i) читают адреса tx * W + i: при W = 32 все в
// одном банке — 32-way конфликт; при W = 33 (padding) — в 32 разных банках.
// Без транспонирования поток tx читает tile_b[i][tx] — банки разные при любом
// W.
template <bool kTransposedB, int kPad>
__global__ void BankKernel(const float* a, const float* b, float* c, int m,
                           int k, int n) {
  __shared__ float tile_a[kBankTile][kBankTile];
  __shared__ float tile_b[kBankTile][kBankTile + kPad];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * kBankTile + ty;
  const int col = blockIdx.x * kBankTile + tx;
  float sum = 0.0f;
  for (int t = 0; t < k; t += kBankTile) {
    tile_a[ty][tx] = (row < m && t + tx < k)
                         ? a[static_cast<std::size_t>(row) * k + t + tx]
                         : 0.0f;
    const float b_value = (t + ty < k && col < n)
                              ? b[static_cast<std::size_t>(t + ty) * n + col]
                              : 0.0f;
    if (kTransposedB) {
      tile_b[tx][ty] = b_value;
    } else {
      tile_b[ty][tx] = b_value;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kBankTile; ++i) {
      sum += tile_a[ty][i] * (kTransposedB ? tile_b[tx][i] : tile_b[i][tx]);
    }
    __syncthreads();
  }
  if (row < m && col < n) {
    c[static_cast<std::size_t>(row) * n + col] = sum;
  }
}

template <bool kTransposedB, int kPad>
void PrintBankRow(const char* layout, const DeviceMatrices& d, Size s) {
  const dim3 block(kBankTile, kBankTile);
  const dim3 grid((s.n + kBankTile - 1) / kBankTile,
                  (s.m + kBankTile - 1) / kBankTile);
  const Stats st = TimeGpu([&] {
    BankKernel<kTransposedB, kPad>
        <<<grid, block>>>(d.a, d.b, d.c, s.m, s.k, s.n);
    CUDA_CHECK(cudaGetLastError());
  });
  const std::string config = "[32][" + std::to_string(kBankTile + kPad) + "]";
  PrintRow(layout, config, st, s);
}

void BenchBankConflicts(Size s) {
  std::printf("\n### Bank conflicts: %d×%d × %d×%d, тайл 32×32\n\n", s.m, s.k,
              s.k, s.n);
  std::printf(
      "| Раскладка B | Массив tile_b | Время ядра, мс [мин–макс] | "
      "GFLOP/s |\n");
  std::printf("|---|---|---|---|\n");
  const DeviceMatrices d = Upload(s);
  PrintBankRow<false, 0>("tile_b[i][tx]", d, s);
  PrintBankRow<false, 1>("tile_b[i][tx]", d, s);
  PrintBankRow<true, 0>("tile_b[tx][i]", d, s);
  PrintBankRow<true, 1>("tile_b[tx][i]", d, s);
  Free(d);
}

void PrintDevice() {
  int device = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::printf("device: %s, compute capability %d.%d, %d SM\n", prop.name,
              prop.major, prop.minor, prop.multiProcessorCount);
  std::printf("warmup=%d repeats=%d, median [min–max]; seed=%u\n", kWarmup,
              kRepeats, kSeed);
}

}  // namespace

int main() {
  PrintDevice();
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  // Обычный FP32 без TF32 и Tensor Cores: тот же режим вычислений, что у своих
  // ядер.
  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
  PrintResources();
  CrossCheck(handle, {1000, 1500, 2000});
  for (Size s : kSizes) {
    BenchSize(handle, s);
  }
  PrintTransfers();
  BenchBankConflicts(kBankSize);
  CUBLAS_CHECK(cublasDestroy(handle));
  return 0;
}
