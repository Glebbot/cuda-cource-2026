#include "io.h"

#include <unistd.h>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <system_error>

namespace {

constexpr std::array<unsigned char, 8> checkpoint_magic{'G', 'L', 'B', '5',
                                                        'F', 'P', '3', '2'};
constexpr uint32_t checkpoint_version = 1;
constexpr std::size_t checkpoint_size_limit = 128 * 1024 * 1024;
constexpr std::size_t checkpoint_header_size = checkpoint_magic.size() + 8;
constexpr std::size_t checkpoint_parameter_limit =
    (checkpoint_size_limit - checkpoint_header_size) / sizeof(float);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

std::ifstream OpenInput(const fs::path& path) {
  std::error_code error;
  if (!fs::is_regular_file(path, error)) {
    throw InputError("not a readable regular file: " + path.string());
  }
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw InputError("cannot open: " + path.string());
  }
  return input;
}

bool SamePath(const fs::path& lhs, const fs::path& rhs) {
  const auto left = fs::weakly_canonical(fs::absolute(lhs));
  const auto right = fs::weakly_canonical(fs::absolute(rhs));
  return left == right ||
         (fs::exists(left) && fs::exists(right) && fs::equivalent(left, right));
}

void CheckOutputType(const fs::path& path) {
  const auto status = fs::symlink_status(path);
  if (fs::exists(status) && !fs::is_regular_file(status)) {
    throw std::runtime_error("output must be a regular file: " + path.string());
  }
}

using File = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

class TemporaryOutput {
 public:
  explicit TemporaryOutput(const fs::path& destination)
      : file_(nullptr, &std::fclose) {
    auto name = (destination.parent_path() / ".lab5-XXXXXX").string();
    const int fd = mkstemp(name.data());
    if (fd < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "create temporary output");
    }
    path_ = name;
    file_.reset(fdopen(fd, "wb"));
    if (!file_) {
      const int error = errno;
      close(fd);
      Remove();
      throw std::system_error(error, std::generic_category(),
                              "open temporary output");
    }
  }

  ~TemporaryOutput() { Remove(); }

  std::FILE* Get() { return file_.get(); }

  void Save(const fs::path& destination) {
    if (std::fclose(file_.release()) != 0) {
      throw std::system_error(errno, std::generic_category(),
                              "close temporary output");
    }
    CheckOutputType(destination);
    fs::rename(path_, destination);
    path_.clear();
  }

 private:
  void Remove() noexcept {
    if (!path_.empty()) {
      std::error_code error;
      fs::remove(path_, error);
    }
  }

  File file_;
  fs::path path_;
};

void WriteBytes(std::FILE* file, const void* data, std::size_t size) {
  if (std::fwrite(data, 1, size, file) != size) {
    throw std::runtime_error("output write failed");
  }
}

void WriteUint(std::FILE* file, uint32_t value) {
  std::array<unsigned char, 4> bytes{};
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<unsigned char>(value >> (8 * i));
  }
  WriteBytes(file, bytes.data(), bytes.size());
}

void WriteFloat(std::FILE* file, float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(value));
  WriteUint(file, bits);
}

uint32_t ReadUint(std::istream& input) {
  std::array<unsigned char, 4> bytes{};
  input.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  if (!input) {
    throw InputError("truncated checkpoint");
  }
  uint32_t value = 0;
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    value |= static_cast<uint32_t>(bytes[i]) << (8 * i);
  }
  return value;
}

}  // namespace

Dataset::Dataset(const fs::path& path) {
  auto input = OpenInput(path);
  const auto size = static_cast<std::streamoff>(input.tellg());
  if (size <= 0 || size % record_size != 0) {
    throw InputError("empty or truncated CIFAR-100 BIN: " + path.string());
  }
  data_.resize(static_cast<std::size_t>(size));
  input.seekg(0);
  input.read(reinterpret_cast<char*>(data_.data()), size);
  if (!input || input.peek() != std::char_traits<char>::eof()) {
    throw InputError("cannot read complete CIFAR-100 BIN: " + path.string());
  }
  for (std::size_t offset = 0; offset < data_.size(); offset += record_size) {
    if (data_[offset] >= 20 || data_[offset + 1] >= 100) {
      throw InputError("invalid label at record " +
                       std::to_string(offset / record_size));
    }
  }
}

std::size_t Dataset::Size() const { return data_.size() / record_size; }

int Dataset::Label(std::size_t index) const {
  return data_[index * record_size + 1];
}

void Dataset::Decode(std::size_t index, float* pixels) const {
  const auto* raw = data_.data() + index * record_size + 2;
  for (int i = 0; i < pixel_count; ++i) {
    pixels[i] = (2.0f / 255.0f) * raw[i] - 1.0f;
  }
}

void CheckOutputPaths(const std::vector<fs::path>& outputs,
                      const std::vector<fs::path>& protected_paths) {
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto& output = outputs[i];
    CheckOutputType(output);
    for (const auto& source : protected_paths) {
      if (SamePath(output, source)) {
        throw std::runtime_error("output aliases an input: " + output.string());
      }
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (SamePath(output, outputs[j])) {
        throw std::runtime_error("output paths alias each other: " +
                                 output.string());
      }
    }
  }
}

std::vector<float> ReadCheckpoint(const fs::path& path,
                                  std::size_t expected_count) {
  if (expected_count == 0 || expected_count > checkpoint_parameter_limit) {
    throw InputError("invalid expected checkpoint parameter count");
  }
  auto input = OpenInput(path);
  const auto bytes = checkpoint_header_size + expected_count * sizeof(float);
  if (input.tellg() != static_cast<std::streamoff>(bytes)) {
    throw InputError("invalid checkpoint size: " + path.string());
  }
  input.seekg(0);
  std::array<unsigned char, checkpoint_magic.size()> magic{};
  input.read(reinterpret_cast<char*>(magic.data()), magic.size());
  if (magic != checkpoint_magic || ReadUint(input) != checkpoint_version ||
      ReadUint(input) != expected_count) {
    throw InputError("invalid checkpoint header: " + path.string());
  }
  std::vector<float> weights(expected_count);
  for (float& weight : weights) {
    const uint32_t bits = ReadUint(input);
    std::memcpy(&weight, &bits, sizeof(weight));
    if (!std::isfinite(weight)) {
      throw InputError("non-finite checkpoint parameter: " + path.string());
    }
  }
  return weights;
}

void WriteCheckpoint(const fs::path& path, const std::vector<float>& weights) {
  if (weights.empty() || weights.size() > checkpoint_parameter_limit) {
    throw std::runtime_error("invalid number of checkpoint parameters");
  }
  TemporaryOutput file(path);
  WriteBytes(file.Get(), checkpoint_magic.data(), checkpoint_magic.size());
  WriteUint(file.Get(), checkpoint_version);
  WriteUint(file.Get(), static_cast<uint32_t>(weights.size()));
  for (float weight : weights) {
    if (!std::isfinite(weight)) {
      throw std::runtime_error("cannot save non-finite model parameters");
    }
    WriteFloat(file.Get(), weight);
  }
  file.Save(path);
}

void WritePredictions(const fs::path& path,
                      const std::vector<int>& predictions) {
  TemporaryOutput file(path);
  for (int prediction : predictions) {
    if (std::fprintf(file.Get(), "%d\n", prediction) < 0) {
      throw std::runtime_error("cannot write predictions");
    }
  }
  file.Save(path);
}

void WriteIndices(const fs::path& path,
                  const std::vector<std::size_t>& indices) {
  TemporaryOutput file(path);
  for (std::size_t index : indices) {
    if (std::fprintf(file.Get(), "%zu\n", index) < 0) {
      throw std::runtime_error("cannot write indices");
    }
  }
  file.Save(path);
}

void WriteActivations(const fs::path& path, const std::vector<float>& values) {
  TemporaryOutput file(path);
  for (float value : values) {
    WriteFloat(file.Get(), value);
  }
  file.Save(path);
}
