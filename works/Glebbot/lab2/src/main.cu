#include <climits>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "cuda_check.h"
#include "kernels.h"

namespace {

enum class Mode { kNaive, kTiled };

struct Options {
  std::string input;
  std::string output;
  Mode mode = Mode::kTiled;
};

// A (m x k) и B (k x n) по строкам.
struct Problem {
  int m = 0;
  int k = 0;
  int n = 0;
  std::vector<float> a;
  std::vector<float> b;
};

void PrintHelp(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " --input <path> --output <path> [--mode naive|tiled]\n"
         "\n"
         "Computes C = A * B on the GPU (FP32, row-major).\n"
         "\n"
         "  --input <path>   'M K N', then A (MxK) and B (KxN) by rows\n"
         "  --output <path>  'M N', then C (MxN) by rows\n"
         "  --mode <mode>    naive (global memory) or tiled (shared memory, "
         "default)\n"
         "  --help           show this message\n"
         "\n"
         "M = 0 or N = 0 gives only the 'M N' header; K = 0 gives a zero C.\n"
         "Exit codes: 0 success, 2 invalid arguments or input, "
         "1 runtime error.\n";
}

// Неверные аргументы или входные данные: сообщение в stderr и код возврата 2.
[[noreturn]] void InputError(const std::string& message) {
  std::cerr << "error: " << message << "\n";
  std::exit(2);
}

// Ошибка записи результата: сообщение в stderr и код возврата 1.
[[noreturn]] void OutputError(const std::string& path) {
  std::cerr << "error: cannot write output file: " << path << "\n";
  std::exit(1);
}

Mode ParseMode(const std::string& value) {
  if (value == "naive") {
    return Mode::kNaive;
  }
  if (value == "tiled") {
    return Mode::kTiled;
  }
  InputError("unknown mode: " + value);
}

Options ParseArgs(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) {
      InputError("missing value for " + arg);
    }
    const std::string value = argv[++i];
    if (arg == "--input") {
      opt.input = value;
    } else if (arg == "--output") {
      opt.output = value;
    } else if (arg == "--mode") {
      opt.mode = ParseMode(value);
    } else {
      InputError("unknown argument: " + arg);
    }
  }
  if (opt.input.empty() || opt.output.empty()) {
    InputError("--input and --output are required (see --help)");
  }
  return opt;
}

std::string ReadToken(std::istream& in) {
  std::string token;
  if (!(in >> token)) {
    InputError("unexpected end of input");
  }
  return token;
}

// Размерность: целое от 0 до INT_MAX, без дробной части и мусора.
int ReadDim(std::istream& in) {
  const std::string token = ReadToken(in);
  char* end = nullptr;
  const long long value = std::strtoll(token.c_str(), &end, 10);
  if (end == token.c_str() || *end != '\0' || value < 0 || value > INT_MAX) {
    InputError("invalid matrix size: " + token);
  }
  return static_cast<int>(value);
}

// Число FP32; мусор вроде "1.5abc" считается ошибкой входа.
float ReadFloat(std::istream& in) {
  const std::string token = ReadToken(in);
  char* end = nullptr;
  const float value = std::strtof(token.c_str(), &end);
  if (end == token.c_str() || *end != '\0') {
    InputError("invalid number: " + token);
  }
  return value;
}

// Матрица читается поэлементно без предварительного resize: заголовок с
// огромными размерами и без данных даёт ошибку входа, а не нехватку памяти.
std::vector<float> ReadMatrix(std::istream& in, int rows, int cols) {
  const std::size_t count = static_cast<std::size_t>(rows) * cols;
  std::vector<float> matrix;
  for (std::size_t i = 0; i < count; ++i) {
    matrix.push_back(ReadFloat(in));
  }
  return matrix;
}

Problem ReadInput(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    InputError("cannot open input file: " + path);
  }
  Problem p;
  p.m = ReadDim(in);
  p.k = ReadDim(in);
  p.n = ReadDim(in);
  p.a = ReadMatrix(in, p.m, p.k);
  p.b = ReadMatrix(in, p.k, p.n);
  std::string extra;
  if (in >> extra) {
    InputError("unexpected data after matrix B: " + extra);
  }
  return p;
}

float* AllocateDevice(std::size_t count) {
  float* device = nullptr;
  CUDA_CHECK(cudaMalloc(&device, count * sizeof(float)));
  return device;
}

float* CopyToDevice(const std::vector<float>& host) {
  float* device = AllocateDevice(host.size());
  const std::size_t bytes = host.size() * sizeof(float);
  CUDA_CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
  return device;
}

void CopyToHost(const float* device, std::vector<float>& host) {
  const std::size_t bytes = host.size() * sizeof(float);
  CUDA_CHECK(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
}

void FreeDevice(float* d_a, float* d_b, float* d_c) {
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
}

// Запускает ядро выбранного режима и ждёт его завершения.
void LaunchMatMul(const float* d_a, const float* d_b, float* d_c,
                  const Problem& p, Mode mode) {
  if (mode == Mode::kNaive) {
    LaunchMatMulNaive(d_a, d_b, d_c, p.m, p.k, p.n, default_tile);
  } else {
    LaunchMatMulTiled(d_a, d_b, d_c, p.m, p.k, p.n, default_tile);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}

// C = A * B на GPU. При M = 0 или N = 0 матрица C пустая, при K = 0 — нулевая;
// в обоих случаях GPU не нужен.
std::vector<float> RunGpu(const Problem& p, Mode mode) {
  std::vector<float> c(static_cast<std::size_t>(p.m) * p.n, 0.0f);
  if (c.empty() || p.k == 0) {
    return c;
  }
  float* d_a = CopyToDevice(p.a);
  float* d_b = CopyToDevice(p.b);
  float* d_c = AllocateDevice(c.size());
  LaunchMatMul(d_a, d_b, d_c, p, mode);
  CopyToHost(d_c, c);
  FreeDevice(d_a, d_b, d_c);
  return c;
}

// Заголовок "M N", затем C по строкам; 9 значащих цифр сохраняют FP32 точно.
// При N = 0 строк нет, файл состоит из заголовка.
void WriteOutput(const std::string& path, int m, int n,
                 const std::vector<float>& c) {
  std::FILE* out = std::fopen(path.c_str(), "w");
  if (out == nullptr) {
    OutputError(path);
  }
  std::fprintf(out, "%d %d\n", m, n);
  const int rows = n > 0 ? m : 0;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < n; ++col) {
      const float value = c[static_cast<std::size_t>(row) * n + col];
      std::fprintf(out, col == 0 ? "%.9g" : " %.9g", value);
    }
    std::fputc('\n', out);
  }
  const bool failed = std::ferror(out) != 0;
  if (std::fclose(out) != 0 || failed) {
    OutputError(path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    PrintHelp(argv[0]);
    return 0;
  }
  const Options opt = ParseArgs(argc, argv);
  const Problem problem = ReadInput(opt.input);
  const std::vector<float> c = RunGpu(problem, opt.mode);
  WriteOutput(opt.output, problem.m, problem.n, c);
  return 0;
}
