#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "model.h"

namespace {

constexpr int kBatch = 2;
constexpr int kPixels = 3 * 32 * 32;
constexpr int kClasses = 100;
constexpr int kHidden = 64;
constexpr float kDelta = 1e-3f;

std::size_t LargestGradient(const std::vector<float>& gradients,
                            std::size_t begin, std::size_t end) {
  const auto by_magnitude = [](float lhs, float rhs) {
    return std::abs(lhs) < std::abs(rhs);
  };
  return std::max_element(gradients.begin() + begin, gradients.begin() + end,
                          by_magnitude) -
         gradients.begin();
}

void CheckParameter(Model& model, const std::vector<float>& inputs,
                    const int* labels, std::vector<float>& weights,
                    std::size_t index, float expected) {
  const float saved = weights[index];
  const float upper = saved + kDelta;
  const float lower = saved - kDelta;
  weights[index] = upper;
  model.LoadWeights(weights);
  const double plus = model.Run(inputs.data(), labels, kBatch, nullptr, 0).loss;
  weights[index] = lower;
  model.LoadWeights(weights);
  const double minus =
      model.Run(inputs.data(), labels, kBatch, nullptr, 0).loss;
  weights[index] = saved;
  const double actual = (plus - minus) / (kBatch * (upper - lower));
  std::cout << "parameter=" << index << " backward=" << expected
            << " finite_diff=" << actual << '\n';
  if (!std::isfinite(expected) || !std::isfinite(actual) ||
      std::abs(actual - expected) > 0.002 + 0.03 * std::abs(expected)) {
    throw std::runtime_error("full-network finite-difference mismatch");
  }
}

void CheckNetwork() {
  std::vector<float> inputs(kBatch * kPixels);
  std::mt19937 rng(17);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  for (auto& pixel : inputs) {
    pixel = distribution(rng);
  }
  const int labels[kBatch] = {13, 61};
  Model model(kBatch, 42);
  auto weights = model.Weights();
  const auto gradients = model.Gradients(inputs.data(), labels, kBatch);
  const auto last_bias = weights.size() - kClasses;
  const auto last_weight = last_bias - kClasses * kHidden;
  const std::array<std::size_t, 3> parameters = {
      LargestGradient(gradients, 0, 3 * 16 * 3 * 3),
      LargestGradient(gradients, last_weight, last_bias),
      last_bias + labels[0]};
  for (auto parameter : parameters) {
    CheckParameter(model, inputs, labels, weights, parameter,
                   gradients[parameter]);
  }
}

}  // namespace

int main() {
  try {
    CheckNetwork();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
