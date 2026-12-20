#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <numeric>
#include <random>
#include <ratio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ops.h"
#include "scan.h"

namespace {

constexpr int class_count = 100;
constexpr double norm_epsilon = 1e-5;

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t size) : size_(size) {
    CheckCuda(cudaMalloc(&data_, size_ * sizeof(T)));
  }

  explicit DeviceBuffer(const std::vector<T>& values)
      : DeviceBuffer(values.size()) {
    CheckCuda(cudaMemcpy(data_, values.data(), size_ * sizeof(T),
                         cudaMemcpyHostToDevice));
  }

  ~DeviceBuffer() { cudaFree(data_); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* Data() const { return data_; }

  std::vector<T> Download() const {
    std::vector<T> values(size_);
    CheckCuda(cudaMemcpy(values.data(), data_, size_ * sizeof(T),
                         cudaMemcpyDeviceToHost));
    return values;
  }

 private:
  std::size_t size_;
  T* data_ = nullptr;
};

void CheckNear(const char* name, std::size_t index, double actual,
               double expected, double absolute = 5e-5,
               double relative = 5e-5) {
  if (!std::isfinite(actual) || !std::isfinite(expected) ||
      std::abs(actual - expected) > absolute + relative * std::abs(expected)) {
    throw std::runtime_error(std::string(name) + "[" + std::to_string(index) +
                             "]: got " + std::to_string(actual) +
                             ", expected " + std::to_string(expected));
  }
}

void CheckVector(const char* name, const std::vector<float>& actual,
                 const std::vector<double>& expected) {
  if (actual.size() != expected.size()) {
    throw std::runtime_error(std::string(name) + ": size mismatch");
  }
  for (std::size_t i = 0; i < actual.size(); ++i) {
    CheckNear(name, i, actual[i], expected[i]);
  }
}

template <typename Objective>
void CheckFiniteDifferences(const char* name, std::vector<float> values,
                            const std::vector<float>& gradient, float step,
                            Objective objective) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float original = values[i];
    const float upper = original + step;
    const float lower = original - step;
    values[i] = upper;
    const double plus = objective(values);
    values[i] = lower;
    const double minus = objective(values);
    values[i] = original;
    const double numerical =
        (plus - minus) / (static_cast<double>(upper) - lower);
    CheckNear(name, i, gradient[i], numerical, 4e-4, 1e-3);
  }
}

struct NormCase {
  int rows;
  int cols;
  std::vector<float> x;
  std::vector<float> gamma;
  std::vector<float> beta;
  std::vector<float> dy;
};

template <typename T>
struct NormForward {
  std::vector<T> y;
  std::vector<T> normalized;
  std::vector<T> inverse_std;
};

template <typename T>
struct NormBackward {
  std::vector<T> dx;
  std::vector<T> dgamma;
  std::vector<T> dbeta;
};

NormCase MakeNormCase(int rows, int cols) {
  const std::size_t size = static_cast<std::size_t>(rows) * cols;
  NormCase data{rows,
                cols,
                std::vector<float>(size),
                std::vector<float>(cols),
                std::vector<float>(cols),
                std::vector<float>(size)};
  for (std::size_t i = 0; i < size; ++i) {
    const int row = static_cast<int>(i / cols);
    const int sample = static_cast<int>((i * 37) % 29) - 14;
    const float shift = (cols > 256 && row == rows - 1) ? 10000.0f : 2.0f * row;
    data.x[i] = row == 0 ? 1.75f : shift + 0.31f * sample;
    data.dy[i] = 0.07f * (static_cast<int>((i * 11) % 19) - 9);
  }
  for (int col = 0; col < cols; ++col) {
    data.gamma[col] = 0.17f * (col % 13 - 5);
    data.beta[col] = 0.11f * (col % 7 - 3);
  }
  return data;
}

NormForward<double> ReferenceNormForward(const NormCase& data) {
  NormForward<double> result{std::vector<double>(data.x.size()),
                             std::vector<double>(data.x.size()),
                             std::vector<double>(data.rows)};
  for (int row = 0; row < data.rows; ++row) {
    const std::size_t offset = static_cast<std::size_t>(row) * data.cols;
    const auto first = data.x.begin() + offset;
    const auto last = first + data.cols;
    const double mean = std::accumulate(first, last, 0.0) / data.cols;
    const double variance = std::accumulate(first, last, 0.0,
                                            [mean](double sum, float value) {
                                              const double delta = value - mean;
                                              return sum + delta * delta;
                                            }) /
                            data.cols;
    const double inv_std = 1.0 / std::sqrt(variance + norm_epsilon);
    result.inverse_std[row] = inv_std;
    for (int col = 0; col < data.cols; ++col) {
      const std::size_t i = offset + col;
      result.normalized[i] = (data.x[i] - mean) * inv_std;
      result.y[i] = result.normalized[i] * data.gamma[col] + data.beta[col];
    }
  }
  return result;
}

NormBackward<double> ReferenceNormBackward(const NormCase& data,
                                           const NormForward<double>& forward) {
  NormBackward<double> result{std::vector<double>(data.x.size()),
                              std::vector<double>(data.cols),
                              std::vector<double>(data.cols)};
  for (int row = 0; row < data.rows; ++row) {
    const std::size_t offset = static_cast<std::size_t>(row) * data.cols;
    double sum = 0.0;
    double product = 0.0;
    for (int col = 0; col < data.cols; ++col) {
      const std::size_t i = offset + col;
      const double g = static_cast<double>(data.dy[i]) * data.gamma[col];
      sum += g;
      product += g * forward.normalized[i];
      result.dgamma[col] += data.dy[i] * forward.normalized[i];
      result.dbeta[col] += data.dy[i];
    }
    for (int col = 0; col < data.cols; ++col) {
      const std::size_t i = offset + col;
      const double g = static_cast<double>(data.dy[i]) * data.gamma[col];
      result.dx[i] = forward.inverse_std[row] *
                     (g - (sum + forward.normalized[i] * product) / data.cols);
    }
  }
  return result;
}

std::pair<NormForward<float>, NormBackward<float>> GpuNorm(
    const NormCase& data) {
  DeviceBuffer<float> x(data.x), gamma(data.gamma), beta(data.beta),
      dy(data.dy);
  DeviceBuffer<float> y(data.x.size()), normalized(data.x.size());
  DeviceBuffer<float> inverse_std(data.rows), dx(data.x.size());
  DeviceBuffer<float> dgamma(data.cols), dbeta(data.cols);
  LayerNormForward(x.Data(), gamma.Data(), beta.Data(), y.Data(),
                   normalized.Data(), inverse_std.Data(), data.rows, data.cols);
  CheckCuda(cudaGetLastError());
  LayerNormBackward(dy.Data(), normalized.Data(), inverse_std.Data(),
                    gamma.Data(), dx.Data(), dgamma.Data(), dbeta.Data(),
                    data.rows, data.cols);
  CheckCuda(cudaGetLastError());
  return {{y.Download(), normalized.Download(), inverse_std.Download()},
          {dx.Download(), dgamma.Download(), dbeta.Download()}};
}

void CheckNormFiniteDifferences(NormCase data,
                                const NormBackward<float>& grads) {
  const auto objective = [&data](std::vector<float> NormCase::*field,
                                 const std::vector<float>& values) {
    data.*field = values;
    const auto y = ReferenceNormForward(data).y;
    return std::inner_product(y.begin(), y.end(), data.dy.begin(), 0.0);
  };
  const auto check = [&data, &objective](const char* name,
                                         std::vector<float> NormCase::*field,
                                         const std::vector<float>& grad) {
    const auto original = data.*field;
    CheckFiniteDifferences(name, original, grad, 1e-4f,
                           [&](const std::vector<float>& values) {
                             return objective(field, values);
                           });
    data.*field = original;
  };
  check("LayerNorm dx finite difference", &NormCase::x, grads.dx);
  check("LayerNorm dgamma finite difference", &NormCase::gamma, grads.dgamma);
  check("LayerNorm dbeta finite difference", &NormCase::beta, grads.dbeta);
}

void CheckLayerNorm(int rows, int cols, bool finite_differences) {
  const NormCase data = MakeNormCase(rows, cols);
  const auto [forward, backward] = GpuNorm(data);
  const auto reference = ReferenceNormForward(data);
  const auto grads = ReferenceNormBackward(data, reference);
  CheckVector("LayerNorm y", forward.y, reference.y);
  CheckVector("LayerNorm normalized", forward.normalized, reference.normalized);
  CheckVector("LayerNorm inverse_std", forward.inverse_std,
              reference.inverse_std);
  CheckVector("LayerNorm dx", backward.dx, grads.dx);
  CheckVector("LayerNorm dgamma", backward.dgamma, grads.dgamma);
  CheckVector("LayerNorm dbeta", backward.dbeta, grads.dbeta);
  if (finite_differences) {
    CheckNormFiniteDifferences(data, backward);
  }
}

struct LossCase {
  std::vector<int> labels;
  std::vector<float> logits;
};

LossCase MakeLossCase() {
  LossCase data{{99, 0, 31, 32, 63}, {}};
  data.logits.resize(data.labels.size() * class_count);
  for (std::size_t i = 0; i < data.logits.size(); ++i) {
    const int row = static_cast<int>(i / class_count);
    const int sample = static_cast<int>((i * 29) % 103) - 51;
    data.logits[i] = row == 0 ? 10000.0f : row * -1100.0f + 0.19f * sample;
  }
  data.logits[class_count + 96] = 10000.0f;
  return data;
}

template <typename T>
struct LossResult {
  std::vector<T> losses;
  std::vector<T> dlogits;
};

LossResult<double> ReferenceCrossEntropy(const std::vector<float>& logits,
                                         const std::vector<int>& labels) {
  LossResult<double> result{std::vector<double>(labels.size()),
                            std::vector<double>(logits.size())};
  for (std::size_t row = 0; row < labels.size(); ++row) {
    const auto start = logits.begin() + row * class_count;
    const double maximum = *std::max_element(start, start + class_count);
    double sum = 0.0;
    for (int col = 0; col < class_count; ++col) {
      const double weight = std::exp(start[col] - maximum);
      result.dlogits[row * class_count + col] = weight;
      sum += weight;
    }
    result.losses[row] = (maximum - start[labels[row]]) + std::log(sum);
    for (int col = 0; col < class_count; ++col) {
      auto& grad = result.dlogits[row * class_count + col];
      const double target = col == labels[row] ? 1.0 : 0.0;
      grad = (grad / sum - target) / labels.size();
    }
  }
  return result;
}

void CheckCrossEntropy() {
  const LossCase data = MakeLossCase();
  const auto reference = ReferenceCrossEntropy(data.logits, data.labels);
  const int rows = static_cast<int>(data.labels.size());
  DeviceBuffer<float> logits(data.logits), losses(rows), losses_only(rows);
  DeviceBuffer<float> dlogits(data.logits.size());
  DeviceBuffer<int> labels(data.labels);
  CrossEntropy(logits.Data(), labels.Data(), losses.Data(), dlogits.Data(),
               rows);
  CheckCuda(cudaGetLastError());
  CrossEntropy(logits.Data(), labels.Data(), losses_only.Data(), nullptr, rows);
  CheckCuda(cudaGetLastError());
  const auto gradient = dlogits.Download();
  CheckVector("CrossEntropy losses", losses.Download(), reference.losses);
  CheckVector("CrossEntropy losses without gradient", losses_only.Download(),
              reference.losses);
  CheckVector("CrossEntropy dlogits", gradient, reference.dlogits);
  const auto mean_loss = [&data](const std::vector<float>& values) {
    const auto ref = ReferenceCrossEntropy(values, data.labels);
    return std::accumulate(ref.losses.begin(), ref.losses.end(), 0.0) /
           ref.losses.size();
  };
  CheckFiniteDifferences("CrossEntropy finite difference", data.logits,
                         gradient, 2e-3f, mean_loss);
}

template <typename Keep>
std::vector<std::size_t> ReferenceIndices(std::size_t size, Keep keep) {
  std::vector<std::size_t> indices(size);
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  indices.erase(std::remove_if(indices.begin(), indices.end(),
                               [&](std::size_t i) { return !keep(i); }),
                indices.end());
  return indices;
}

void CheckIndexList(const char* name, const std::vector<std::size_t>& actual,
                    const std::vector<std::size_t>& expected,
                    std::size_t size) {
  if (actual != expected) {
    throw std::runtime_error(std::string(name) + ": wrong indices for length " +
                             std::to_string(size));
  }
}

void CheckCompaction(const std::vector<int>& mask) {
  const auto expected = ReferenceIndices(
      mask.size(), [&](std::size_t i) { return mask[i] != 0; });
  CheckIndexList("CompactMask", CompactMask(mask), expected, mask.size());

  std::vector<int> labels(mask.size());
  std::vector<int> predictions(mask.size());
  for (std::size_t i = 0; i < mask.size(); ++i) {
    labels[i] = static_cast<int>(i % class_count);
    predictions[i] = mask[i] != 0 ? (labels[i] + 1) % class_count : labels[i];
  }
  const auto mismatches = ReferenceIndices(
      mask.size(), [&](std::size_t i) { return predictions[i] != labels[i]; });
  CheckIndexList("ErrorIndices", ErrorIndices(predictions, labels), mismatches,
                 mask.size());
}

void CheckScan() {
  constexpr std::size_t scan_check_sizes[] = {
      0, 1, 255, 256, 511, 512, 513, 1027, 512 * 512, 512 * 512 + 17};
  std::mt19937 generator(1234);
  for (const std::size_t size : scan_check_sizes) {
    std::vector<int> mask(size);
    for (std::size_t i = 0; i < size; ++i) {
      if (generator() % 7 < 2 || i % 512 == 511 || i + 1 == size) {
        mask[i] = (i % 2 == 0) ? -3 : 2;
      }
    }
    CheckCompaction(mask);
  }
  CheckCompaction(std::vector<int>(513, 0));
  CheckCompaction(std::vector<int>(513, 1));
  try {
    ErrorIndices({0}, {});
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("ErrorIndices accepted unequal lengths");
}

void CheckEmptyOps() {
  LayerNormForward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 5);
  LayerNormBackward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, 0, 5);
  CrossEntropy(nullptr, nullptr, nullptr, nullptr, 0);
  CheckCuda(cudaGetLastError());
}

void TimeScan() {
  constexpr std::size_t benchmark_size = 1u << 20;
  constexpr int benchmark_repetitions = 10;
  std::mt19937 generator(1234);
  std::vector<int> mask(benchmark_size);
  std::generate(mask.begin(), mask.end(), [&] { return generator() % 4 == 0; });
  const std::size_t expected_count = CompactMask(mask).size();  // Warm-up call.
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < benchmark_repetitions; ++i) {
    if (CompactMask(mask).size() != expected_count) {
      throw std::runtime_error("Compaction count changed between runs");
    }
  }
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - start;
  std::printf(
      "CompactMask (%zu entries, %zu selected): %.3f ms/call "
      "(including allocations and copies)\n",
      benchmark_size, expected_count, elapsed.count() / benchmark_repetitions);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--time-scan") {
      TimeScan();
      return 0;
    }
    if (argc != 1) {
      std::fputs("Usage: lab5_ops_check [--time-scan]\n", stderr);
      return 2;
    }
    CheckEmptyOps();
    CheckLayerNorm(1, 1, false);
    CheckLayerNorm(3, 5, true);
    CheckLayerNorm(11, 513, false);
    CheckCrossEntropy();
    CheckScan();
    std::puts("LayerNorm, cross-entropy, and scan checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
