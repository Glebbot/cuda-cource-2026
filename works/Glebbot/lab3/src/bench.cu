#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "cuda_check.h"
#include "kernels.h"

namespace {

constexpr unsigned seed = 2026;
constexpr int max_dimension = 8192;
constexpr std::size_t max_pixels = 32 * 1024 * 1024;
constexpr int max_block_threads = 1024;

struct Size {
  int width;
  int height;

  std::size_t Bytes() const { return static_cast<std::size_t>(width) * height; }
};

struct Options {
  std::vector<Size> sizes = {{641, 479}, {1920, 1080}, {3840, 2160}};
  std::vector<dim3> blocks = {{8, 8}, {16, 16}, {32, 8}, {32, 16}};
  std::vector<SobelMode> modes = {SobelMode::kGlobal, SobelMode::kShared};
  int warmup = 5;
  int iterations = 20;
  int samples = 11;
};

struct Stats {
  double median;
  double min;
  double max;
};

struct Events {
  cudaEvent_t start;
  cudaEvent_t stop;
};

struct Buffers {
  unsigned char* host_input;
  unsigned char* host_output;
  unsigned char* device_input;
  unsigned char* device_output;
};

void PrintUsage(std::FILE* stream, const char* program) {
  std::fprintf(stream,
               "Usage: %s [--size WxH] [--block XxY] "
               "[--mode global|shared|both]\n"
               "       [--warmup N] [--iterations N] [--samples N]\n"
               "       %s --help\n",
               program, program);
  std::fprintf(stream,
               "Default: 641x479, 1920x1080, 3840x2160; "
               "8x8, 16x16, 32x8, 32x16; both modes.\n"
               "Warmup: 5 (0-100); launches per sample: 20 (1-1000); "
               "samples: 11 (1-101).\n"
               "At most %d per image axis, %zu pixels, and %d threads per "
               "block.\n",
               max_dimension, max_pixels, max_block_threads);
}

int ParseInt(std::string_view text, int min, int max) {
  int value = 0;
  const char* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value < min ||
      value > max) {
    throw std::invalid_argument(
        "expected an integer in [" + std::to_string(min) + ", " +
        std::to_string(max) + "]: " + std::string(text));
  }
  return value;
}

Size ParseShape(std::string_view text, int max_axis) {
  const auto separator = text.find('x');
  if (separator == std::string_view::npos) {
    throw std::invalid_argument("expected WxH: " + std::string(text));
  }
  return {ParseInt(text.substr(0, separator), 1, max_axis),
          ParseInt(text.substr(separator + 1), 1, max_axis)};
}

Size ParseSize(std::string_view text) {
  const Size size = ParseShape(text, max_dimension);
  if (size.Bytes() > max_pixels) {
    throw std::invalid_argument("image exceeds the pixel limit");
  }
  return size;
}

dim3 ParseBlock(std::string_view text) {
  const Size block = ParseShape(text, max_block_threads);
  if (block.width * block.height > max_block_threads) {
    throw std::invalid_argument("block exceeds the thread limit");
  }
  return dim3(block.width, block.height);
}

std::vector<SobelMode> ParseModes(std::string_view text) {
  if (text == "global") {
    return {SobelMode::kGlobal};
  }
  if (text == "shared") {
    return {SobelMode::kShared};
  }
  if (text == "both") {
    return {SobelMode::kGlobal, SobelMode::kShared};
  }
  throw std::invalid_argument("expected global, shared, or both for --mode");
}

void SetOption(Options& options, std::string_view key, std::string_view value) {
  if (key == "--size") {
    options.sizes = {ParseSize(value)};
  } else if (key == "--block") {
    options.blocks = {ParseBlock(value)};
  } else if (key == "--mode") {
    options.modes = ParseModes(value);
  } else if (key == "--warmup") {
    options.warmup = ParseInt(value, 0, 100);
  } else if (key == "--iterations") {
    options.iterations = ParseInt(value, 1, 1000);
  } else if (key == "--samples") {
    options.samples = ParseInt(value, 1, 101);
  } else {
    throw std::invalid_argument("unknown option: " + std::string(key));
  }
}

const char* KernelName(SobelMode mode, dim3 block) {
  if (mode == SobelMode::kGlobal) {
    return "global";
  }
#ifndef LAB3_BASELINE_TILE
  if (block.x == 32 && block.y == 8) {
    return "shared-packed";
  }
#endif
  return "shared-linear";
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view key = argv[i];
    if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
      throw std::invalid_argument("missing value for " + std::string(key));
    }
    SetOption(options, key, argv[++i]);
  }
  return options;
}

Buffers Allocate(std::size_t bytes) {
  Buffers buffers{};
  CUDA_CHECK(cudaMallocHost(&buffers.host_input, bytes));
  CUDA_CHECK(cudaMallocHost(&buffers.host_output, bytes));
  CUDA_CHECK(cudaMalloc(&buffers.device_input, bytes));
  CUDA_CHECK(cudaMalloc(&buffers.device_output, bytes));
  return buffers;
}

void GenerateInput(unsigned char* input, std::size_t bytes) {
  std::mt19937 rng(seed);
  for (std::size_t i = 0; i < bytes; ++i) {
    input[i] = static_cast<unsigned char>(rng() & 0xffu);
  }
}

void Free(const Buffers& buffers) {
  CUDA_CHECK(cudaFree(buffers.device_output));
  CUDA_CHECK(cudaFree(buffers.device_input));
  CUDA_CHECK(cudaFreeHost(buffers.host_output));
  CUDA_CHECK(cudaFreeHost(buffers.host_input));
}

Stats Summarize(std::vector<double>& times) {
  std::sort(times.begin(), times.end());
  const std::size_t middle = times.size() / 2;
  const double median = times.size() % 2 == 0
                            ? (times[middle - 1] + times[middle]) / 2.0
                            : times[middle];
  return {median, times.front(), times.back()};
}

// Both the operation and the events use the default stream.
template <typename Operation>
Stats TimeGpu(Events events, int samples, int iterations, Operation operation) {
  std::vector<double> times;
  times.reserve(samples);
  for (int sample = 0; sample < samples; ++sample) {
    CUDA_CHECK(cudaEventRecord(events.start));
    for (int i = 0; i < iterations; ++i) {
      operation();
    }
    CUDA_CHECK(cudaEventRecord(events.stop));
    CUDA_CHECK(cudaEventSynchronize(events.stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, events.start, events.stop));
    times.push_back(static_cast<double>(ms) / iterations);
  }
  return Summarize(times);
}

void BenchKernel(const Options& options, Events events, const Buffers& buffers,
                 Size size, dim3 block, SobelMode mode) {
  const auto launch = [&] {
    LaunchSobel(buffers.device_input, buffers.device_output, size.width,
                size.height, block, mode);
  };
  // No extra launches: a single configuration with 1/1/1 launches twice.
  for (int i = 0; i < options.warmup; ++i) {
    launch();
  }
  const Stats stats =
      TimeGpu(events, options.samples, options.iterations, launch);
  std::printf("| %s | %ux%u | %.6f | %.6f | %.6f |\n", KernelName(mode, block),
              block.x, block.y, stats.median, stats.min, stats.max);
}

void BenchKernels(const Options& options, Events events, const Buffers& buffers,
                  Size size) {
  std::printf(
      "\n| Mode | Block | Median ms/launch | Min | Max |\n"
      "|---|---|---:|---:|---:|\n");
  for (const SobelMode mode : options.modes) {
    for (const dim3 block : options.blocks) {
      BenchKernel(options, events, buffers, size, block, mode);
    }
  }
}

Stats TimeCopy(Events events, int samples, unsigned char* dst,
               const unsigned char* src, std::size_t bytes,
               cudaMemcpyKind kind) {
  return TimeGpu(events, samples, 1,
                 [&] { CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind)); });
}

void PrintTransfers(Stats h2d, Stats d2h) {
  std::printf(
      "\n| Pinned transfer | Median ms/copy | Min | Max |\n"
      "|---|---:|---:|---:|\n"
      "| H2D | %.6f | %.6f | %.6f |\n"
      "| D2H | %.6f | %.6f | %.6f |\n",
      h2d.median, h2d.min, h2d.max, d2h.median, d2h.min, d2h.max);
}

void BenchSize(const Options& options, Size size) {
  const std::size_t bytes = size.Bytes();
  const Buffers buffers = Allocate(bytes);
  GenerateInput(buffers.host_input, bytes);
  Events events{};
  CUDA_CHECK(cudaEventCreate(&events.start));
  CUDA_CHECK(cudaEventCreate(&events.stop));
  std::printf("\n### %dx%d (%zu bytes)\n", size.width, size.height, bytes);
  const Stats h2d = TimeCopy(events, options.samples, buffers.device_input,
                             buffers.host_input, bytes, cudaMemcpyHostToDevice);
  BenchKernels(options, events, buffers, size);
  const Stats d2h =
      TimeCopy(events, options.samples, buffers.host_output,
               buffers.device_output, bytes, cudaMemcpyDeviceToHost);
  PrintTransfers(h2d, d2h);
  CUDA_CHECK(cudaEventDestroy(events.stop));
  CUDA_CHECK(cudaEventDestroy(events.start));
  Free(buffers);
}

void Run(const Options& options) {
  std::printf("Sobel: warmup=%d iterations=%d samples=%d seed=%u\n",
              options.warmup, options.iterations, options.samples, seed);
  for (const Size size : options.sizes) {
    BenchSize(options, size);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintUsage(stdout, argv[0]);
    return 0;
  }
  try {
    Run(ParseOptions(argc, argv));
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "%s\n", error.what());
    PrintUsage(stderr, argv[0]);
    return 2;
  }
  return 0;
}
