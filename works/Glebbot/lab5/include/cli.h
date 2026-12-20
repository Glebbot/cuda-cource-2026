#pragma once

#include <cstddef>
#include <filesystem>

struct Options {
  bool train = false;
  bool shuffle = true;
  int batch = 16;
  std::size_t steps = 768;
  std::size_t epochs = 0;
  std::size_t validation = 0;
  unsigned seed = 42;
  float learning_rate = 0.03f;
  std::filesystem::path input;
  std::filesystem::path output;
  std::filesystem::path errors;
  std::filesystem::path initial;
  std::filesystem::path validation_indices;
  std::filesystem::path activations;
};

Options ParseOptions(int argc, char** argv);
void PrintHelp();
