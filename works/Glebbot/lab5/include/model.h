#ifndef WORKS_GLEBBOT_LAB5_INCLUDE_MODEL_H_
#define WORKS_GLEBBOT_LAB5_INCLUDE_MODEL_H_

#include <cstddef>
#include <memory>
#include <vector>

struct BatchResult {
  double loss;
  int correct;
};

class Model {
 public:
  Model(int max_batch, unsigned seed);
  ~Model();

  // Host buffers: input is FP32 NCHW, labels are CIFAR-100 fine labels.
  // Predictions may be null. Loss is summed over the batch.
  // A zero learning rate evaluates without changing weights or momentum.
  BatchResult Run(const float* input, const int* labels, int count,
                  int* predictions, float learning_rate);

  std::vector<float> Weights() const;
  void LoadWeights(const std::vector<float>& weights);
  static std::size_t WeightCount();

  // Mean-loss gradients in checkpoint order, without updating the model.
  std::vector<float> Gradients(const float* input, const int* labels,
                               int count);
  // Diagnostic snapshot: Conv stages, Linear1, post-norm ReLU, Linear2 ReLU,
  // logits.
  std::vector<float> Activations(const float* input, const int* labels,
                                 int count);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // WORKS_GLEBBOT_LAB5_INCLUDE_MODEL_H_
