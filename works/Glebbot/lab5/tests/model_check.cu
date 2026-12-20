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

constexpr int check_batch_size = 2;
constexpr int pixel_count = 3 * 32 * 32;
constexpr int class_count = 100;
constexpr int last_hidden_features = 64;
constexpr float gradient_delta = 1e-3f;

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
  const float upper = saved + gradient_delta;
  const float lower = saved - gradient_delta;
  weights[index] = upper;
  model.LoadWeights(weights);
  const double plus =
      model.Run(inputs.data(), labels, check_batch_size, nullptr, 0).loss;
  weights[index] = lower;
  model.LoadWeights(weights);
  const double minus =
      model.Run(inputs.data(), labels, check_batch_size, nullptr, 0).loss;
  weights[index] = saved;
  const double actual = (plus - minus) / (check_batch_size * (upper - lower));
  std::cout << "parameter=" << index << " backward=" << expected
            << " finite_diff=" << actual << '\n';
  if (!std::isfinite(expected) || !std::isfinite(actual) ||
      std::abs(actual - expected) > 0.002 + 0.03 * std::abs(expected)) {
    throw std::runtime_error("full-network finite-difference mismatch");
  }
}

void CheckNetwork() {
  std::vector<float> inputs(check_batch_size * pixel_count);
  std::mt19937 rng(17);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  for (auto& pixel : inputs) {
    pixel = distribution(rng);
  }
  const int labels[check_batch_size] = {13, 61};
  Model model(check_batch_size, 42);
  auto weights = model.Weights();
  const auto gradients =
      model.Gradients(inputs.data(), labels, check_batch_size);
  const auto last_bias = weights.size() - class_count;
  const auto last_weight = last_bias - class_count * last_hidden_features;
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
