#pragma once

#include <array>
#include <cstdint>
#include <memory>

#include "device.cuh"

namespace lab4 {

inline constexpr int hidden_size = 16;
inline constexpr int w1_offset = 0;
inline constexpr int b1_offset = w1_offset + hidden_size;
inline constexpr int w2_offset = b1_offset + hidden_size;
inline constexpr int b2_offset = w2_offset + hidden_size;
inline constexpr int param_count = b2_offset + 1;
inline constexpr float pi = 3.14159265358979323846f;
using Params = std::array<float, param_count>;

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
