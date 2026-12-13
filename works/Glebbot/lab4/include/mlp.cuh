#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "device.cuh"

namespace lab4 {

inline constexpr int kHidden = 16;
inline constexpr int kW1 = 0;
inline constexpr int kB1 = kW1 + kHidden;
inline constexpr int kW2 = kB1 + kHidden;
inline constexpr int kB2 = kW2 + kHidden;
inline constexpr int kParamCount = kB2 + 1;
inline constexpr float kPi = 3.14159265358979323846f;
using Params = std::array<float, kParamCount>;

Params InitialWeights(std::uint32_t seed);

class Mlp {
 public:
  Mlp(int capacity, const Params& weights);
  ~Mlp();
  Mlp(const Mlp&) = delete;
  Mlp& operator=(const Mlp&) = delete;

  cudaStream_t GetStream() const;
  // Inputs and outputs are device pointers. x must already be scaled by pi.
  const float* Forward(const float* x, int batch);
  const float* Step(const float* x, const float* target, int batch, float lr,
                    bool fused_update = true);
  Params Weights() const;
  Params Gradients() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace lab4
