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
constexpr int sample_count = 5;
constexpr float learning_rate = 0.05f;
constexpr float difference_step = 1e-3f;
using Samples = std::array<float, sample_count>;
const Samples sample_x{-0.83f, -0.37f, 0.12f, 0.48f, 0.96f};  // Already x/pi.
const Samples sample_y{-0.27f, 0.86f, 0.53f, -0.11f, 0.37f};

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
  constexpr int reduce_capacity = 70001;
  Stream stream;
  Buffer input(reduce_capacity);
  Reduce reduce(reduce_capacity);
  std::mt19937 rng(173);
  std::uniform_real_distribution<float> random(0, 1);
  std::vector<float> values(reduce_capacity);
  for (float& value : values) {
    value = random(rng);
  }
  CopyToDevice(input.Data(), values.data(), values.size(), stream);
  for (int count : {1, 37, block_size, block_size + 1, 1031, reduce_capacity}) {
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
  Mlp model(sample_count + 3,
            params);  // An incomplete batch relative to the allocation.
  Buffer x(sample_count), y(sample_count);
  CopyToDevice(x.Data(), sample_x.data(), sample_count, model.GetStream());
  CopyToDevice(y.Data(), sample_y.data(), sample_count, model.GetStream());
  Result result{};
  const float* pred = model.Forward(x.Data(), sample_count);
  CopyToHost(result.pred.data(), pred, sample_count, model.GetStream());
  const float* loss = model.Step(x.Data(), y.Data(), sample_count, lr, fused);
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
    for (int i = 0; i < hidden_size; ++i) {
      params[b1_offset + i] = 0.02f * (i - 8);
    }
    params[b2_offset] = 0.1f;
    const auto result = Run(params, learning_rate, true);
    const auto baseline = Run(params, learning_rate, false);
    for (int i = 0; i < param_count; ++i) {
      Close(result.after[i], baseline.after[i], 1e-7f, 1e-6f,
            "fused vs split SGD");
    }
    for (int i :
         {w1_offset, w1_offset + 8, b1_offset + 3, w2_offset + 5, b2_offset}) {
      auto plus = params;
      auto minus = params;
      plus[i] += difference_step;
      minus[i] -= difference_step;
      const float estimate =
          (Run(plus, 0, true).loss - Run(minus, 0, true).loss) /
          (2 * difference_step);
      Close(result.grad[i], estimate, 2e-4f, 3e-3f, "central difference");
    }
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    Print("x", sample_x);
    Print("y", sample_y);
    Print("params", params);
    Print("pred", result.pred);
    Print("loss", std::array{result.loss});
    Print("grad", result.grad);
    Print("after", result.after);
    Print("lr", std::array{learning_rate});
    std::cerr << "Reduce, finite differences and fused SGD checks passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
