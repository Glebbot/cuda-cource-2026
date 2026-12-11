#include <cuda_runtime.h>

#include <cstdio>
#include <exception>
#include <string>
#include <string_view>

#include "cuda_check.h"
#include "image.h"
#include "kernels.h"

namespace {

struct Options {
  std::string input;
  std::string output;
  SobelMode mode = SobelMode::kGlobal;
  bool has_mode = false;
};

void PrintUsage(std::FILE* out) {
  std::fputs(
      "Usage: submission --input <png> --output <png> [--mode global|shared]\n"
      "       submission --help\n"
      "Input: 8-bit RGB or grayscale PNG without transparency.\n"
      "Output: 8-bit grayscale PNG of the same size without transparency.\n"
      "Modes: global (default) reads directly; shared loads tiles with halo.\n",
      out);
}

bool SetMode(std::string_view value, Options& options) {
  if (options.has_mode) {
    return false;
  }
  if (value == "global") {
    options.mode = SobelMode::kGlobal;
  } else if (value == "shared") {
    options.mode = SobelMode::kShared;
  } else {
    return false;
  }
  options.has_mode = true;
  return true;
}

bool SetPath(std::string_view value, std::string& path) {
  if (!path.empty()) {
    return false;
  }
  path = value;
  return true;
}

bool SetOption(std::string_view key, std::string_view value, Options& options) {
  if (value.empty() || value.substr(0, 2) == "--") {
    return false;
  }
  if (key == "--input") {
    return SetPath(value, options.input);
  }
  if (key == "--output") {
    return SetPath(value, options.output);
  }
  return key == "--mode" && SetMode(value, options);
}

bool ParseArgs(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 == argc || !SetOption(argv[i], argv[i + 1], options)) {
      std::fprintf(stderr, "Invalid option or value: %s\n", argv[i]);
      return false;
    }
  }
  if (options.input.empty() || options.output.empty()) {
    std::fputs("Both --input and --output are required.\n", stderr);
    return false;
  }
  return true;
}

GrayImage RunGpu(const GrayImage& input, SobelMode mode) {
  GrayImage output{input.width, input.height,
                   std::vector<unsigned char>(input.pixels.size())};
  const auto bytes = input.pixels.size();
  unsigned char* device_input = nullptr;
  unsigned char* device_output = nullptr;
  CUDA_CHECK(cudaMalloc(&device_input, bytes));
  CUDA_CHECK(cudaMalloc(&device_output, bytes));
  CUDA_CHECK(cudaMemcpy(device_input, input.pixels.data(), bytes,
                        cudaMemcpyHostToDevice));
  const dim3 block = mode == SobelMode::kShared ? dim3(32, 8) : dim3(16, 16);
  LaunchSobel(device_input, device_output, input.width, input.height, block,
              mode);
  CUDA_CHECK(cudaMemcpy(output.pixels.data(), device_output, bytes,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(device_output));
  CUDA_CHECK(cudaFree(device_input));
  return output;
}

int Run(const Options& options) {
  GrayImage input;
  const auto read_error = ReadGrayPng(options.input, input);
  if (!read_error.empty()) {
    std::fprintf(stderr, "Input %s: %s\n", options.input.c_str(),
                 read_error.c_str());
    return 2;
  }
  const auto output = RunGpu(input, options.mode);
  const auto write_error = WriteGrayPng(options.output, output);
  if (!write_error.empty()) {
    std::fprintf(stderr, "Output %s: %s\n", options.output.c_str(),
                 write_error.c_str());
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintUsage(stdout);
    return 0;
  }
  try {
    Options options;
    if (!ParseArgs(argc, argv, options)) {
      PrintUsage(stderr);
      return 2;
    }
    return Run(options);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Runtime error: %s\n", error.what());
    return 1;
  }
}
