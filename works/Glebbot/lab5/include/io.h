#pragma once

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

class InputError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Dataset {
 public:
  static constexpr int pixel_count = 3 * 32 * 32;

  explicit Dataset(const fs::path& path);
  std::size_t Size() const;
  int Label(std::size_t index) const;
  void Decode(std::size_t index, float* pixels) const;

 private:
  static constexpr int record_size = pixel_count + 2;
  std::vector<unsigned char> data_;
};

void CheckOutputPaths(const std::vector<fs::path>& outputs,
                      const std::vector<fs::path>& protected_paths);
std::vector<float> ReadCheckpoint(const fs::path& path,
                                  std::size_t expected_count);
void WriteCheckpoint(const fs::path& path, const std::vector<float>& weights);
void WritePredictions(const fs::path& path,
                      const std::vector<int>& predictions);
void WriteIndices(const fs::path& path,
                  const std::vector<std::size_t>& indices);
void WriteActivations(const fs::path& path, const std::vector<float>& values);
