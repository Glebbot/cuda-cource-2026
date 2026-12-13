#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "kernels.cuh"
#include "mlp.cuh"

namespace {

using namespace lab4;
constexpr int kBatch = 5;
constexpr float kLr = 0.05f;
constexpr float kStep = 1e-3f;
using Samples = std::array<float, kBatch>;
const Samples kX{-0.83f, -0.37f, 0.12f, 0.48f, 0.96f};  // Already x/pi.
const Samples kY{-0.27f, 0.86f, 0.53f, -0.11f, 0.37f};

void Close(float actual, float expected, float atol, float rtol,
           const char* label) {
  if (!std::isfinite(actual) || !std::isfinite(expected) ||
      std::abs(actual - expected) > atol + rtol * std::abs(expected)) {
    throw std::runtime_error(std::string(label) + ": got " +
                             std::to_string(actual) + ", expected " +
                             std::to_string(expected));
  }
}

void CheckReduce() {
  constexpr int kCapacity = 70001;
  Stream stream;
  Buffer input(kCapacity);
  Reduce reduce(kCapacity);
  std::mt19937 rng(173);
  std::uniform_real_distribution<float> random(0, 1);
  std::vector<float> values(kCapacity);
  for (float& value : values) {
    value = random(rng);
  }
  CopyToDevice(input.Data(), values.data(), values.size(), stream);
  for (int count : {1, 37, kBlock, kBlock + 1, 1031, kCapacity}) {
    const float* scalar = reduce.Run(input.Data(), count, 1.0f / count, stream);
    float actual = 0.0f;
    CopyToHost(&actual, scalar, 1, stream);
    const float expected =
        thrust::reduce(thrust::cuda::par.on(stream), input.Data(),
                       input.Data() + count, 0.0f) /
        count;
    Close(actual, expected, 2e-6f, 2e-6f, "Reduce vs Thrust");
  }
}

struct Result {
  Samples pred;
  float loss;
  Params grad, after;
};

Result Run(const Params& params, float lr, bool fused) {
  Mlp model(kBatch + 3,
            params);  // An incomplete batch relative to the allocation.
  Buffer x(kBatch), y(kBatch);
  CopyToDevice(x.Data(), kX.data(), kBatch, model.GetStream());
  CopyToDevice(y.Data(), kY.data(), kBatch, model.GetStream());
  Result result{};
  const float* pred = model.Forward(x.Data(), kBatch);
  CopyToHost(result.pred.data(), pred, kBatch, model.GetStream());
  const float* loss = model.Step(x.Data(), y.Data(), kBatch, lr, fused);
  CopyToHost(&result.loss, loss, 1, model.GetStream());
  result.grad = model.Gradients();
  result.after = model.Weights();
  return result;
}

template <class Values>
void Print(const char* key, const Values& values) {
  std::cout << key;
  for (float v : values) {
    std::cout << ' ' << v;
  }
  std::cout << '\n';
}

}  // namespace

int main() {
  try {
    CheckReduce();
    auto params = InitialWeights(42);
    for (int i = 0; i < kHidden; ++i) {
      params[kB1 + i] = 0.02f * (i - 8);
    }
    params[kB2] = 0.1f;
    const auto result = Run(params, kLr, true);
    const auto baseline = Run(params, kLr, false);
    for (int i = 0; i < kParamCount; ++i) {
      Close(result.after[i], baseline.after[i], 1e-7f, 1e-6f,
            "fused vs split SGD");
    }
    for (int i : {kW1, kW1 + 8, kB1 + 3, kW2 + 5, kB2}) {
      auto plus = params;
      auto minus = params;
      plus[i] += kStep;
      minus[i] -= kStep;
      const float estimate =
          (Run(plus, 0, true).loss - Run(minus, 0, true).loss) / (2 * kStep);
      Close(result.grad[i], estimate, 2e-4f, 3e-3f, "central difference");
    }
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    Print("x", kX);
    Print("y", kY);
    Print("params", params);
    Print("pred", result.pred);
    Print("loss", std::array{result.loss});
    Print("grad", result.grad);
    Print("after", result.after);
    Print("lr", std::array{kLr});
    std::cerr << "Reduce, finite differences and fused SGD checks passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
