#ifdef LAB5_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

#include "cli.h"
#include "io.h"
#include "model.h"
#include "scan.h"

namespace {

class ProfileRange {
 public:
  explicit ProfileRange([[maybe_unused]] const char* name) {
#ifdef LAB5_NVTX
    nvtxRangePushA(name);
#endif
  }
  ~ProfileRange() {
#ifdef LAB5_NVTX
    nvtxRangePop();
#endif
  }
};

class HostBatch {
 public:
  explicit HostBatch(int capacity)
      : pixels_(static_cast<std::size_t>(capacity) * pixel_count),
        labels_(capacity) {}

  void Prepare(const Dataset& dataset, const std::size_t* indices, int count) {
    for (int i = 0; i < count; ++i) {
      dataset.Decode(indices[i], pixels_.data() + i * pixel_count);
      labels_[i] = dataset.Label(indices[i]);
    }
  }

  const float* Pixels() const { return pixels_.data(); }
  const int* Labels() const { return labels_.data(); }
  int Capacity() const { return static_cast<int>(labels_.size()); }

 private:
  static constexpr int pixel_count = Dataset::pixel_count;
  std::vector<float> pixels_;
  std::vector<int> labels_;
};

struct Metrics {
  double loss = 0;
  std::size_t correct = 0;
  std::size_t count = 0;

  void Add(BatchResult batch, int size) {
    loss += batch.loss;
    correct += batch.correct;
    count += size;
  }

  void Print(const char* split) const {
    if (count != 0) {
      std::cout << split << "_loss=" << loss / count << ' ' << split
                << "_top1=" << static_cast<double>(correct) / count << ' ';
    }
  }
};

class Batches {
 public:
  Batches(Model& model, const Dataset& data, const Options& options)
      : model_(model),
        data_(data),
        host_(options.batch),
        activations_(options.activations) {}

  int Size(std::size_t remaining) const {
    return std::min<std::size_t>(remaining, host_.Capacity());
  }

  BatchResult Run(const std::size_t* indices, int count, float lr,
                  int* predictions = nullptr) {
    ProfileRange step(lr > 0.0f ? "train step" : "eval batch");
    {
      ProfileRange prepare("prepare batch");
      host_.Prepare(data_, indices, count);
    }
    if (!activations_.empty()) {
      WriteActivations(activations_, model_.Activations(host_.Pixels(),
                                                        host_.Labels(), count));
      activations_.clear();
    }
    return model_.Run(host_.Pixels(), host_.Labels(), count, predictions, lr);
  }

  Metrics Evaluate(const std::vector<std::size_t>& indices,
                   int* predictions = nullptr) {
    Metrics metrics;
    for (std::size_t offset = 0; offset < indices.size();) {
      const int count = Size(indices.size() - offset);
      int* output = predictions != nullptr ? predictions + offset : nullptr;
      metrics.Add(Run(indices.data() + offset, count, 0.0f, output), count);
      offset += count;
    }
    return metrics;
  }

 private:
  Model& model_;
  const Dataset& data_;
  HostBatch host_;
  fs::path activations_;
};

std::vector<std::size_t> Indices(std::size_t size) {
  std::vector<std::size_t> indices(size);
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  return indices;
}

std::size_t StepBudget(const Options& options, std::size_t train_size) {
  if (options.epochs == 0) {
    return options.steps;
  }
  const std::size_t steps_per_epoch = 1 + (train_size - 1) / options.batch;
  if (options.epochs >
      std::numeric_limits<std::size_t>::max() / steps_per_epoch) {
    throw InputError("epoch count is too large");
  }
  return options.epochs * steps_per_epoch;
}

float LearningRate(const Options& options, std::size_t step,
                   std::size_t budget) {
  constexpr double pi = 3.14159265358979323846;
  const double progress =
      budget == 1 ? 0.0 : static_cast<double>(step) / (budget - 1);
  return options.learning_rate * (0.1 + 0.45 * (1.0 + std::cos(pi * progress)));
}

Metrics TrainEpoch(Batches& batches, const std::vector<std::size_t>& train,
                   const Options& options, std::size_t& step,
                   std::size_t budget) {
  Metrics metrics;
  for (std::size_t offset = 0; offset < train.size() && step < budget; ++step) {
    const int count = batches.Size(train.size() - offset);
    metrics.Add(batches.Run(train.data() + offset, count,
                            LearningRate(options, step, budget)),
                count);
    offset += count;
  }
  return metrics;
}

void Fit(Batches& batches, std::vector<std::size_t>& train,
         const std::vector<std::size_t>& validation, const Options& options) {
  const std::size_t budget = StepBudget(options, train.size());
  std::mt19937 rng(options.seed);
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t epoch = 0, step = 0; step < budget; ++epoch) {
    if (options.shuffle) {
      std::shuffle(train.begin(), train.end(), rng);
    }
    const Metrics train_metrics =
        TrainEpoch(batches, train, options, step, budget);
    const Metrics validation_metrics = batches.Evaluate(validation);
    std::cout << "epoch=" << epoch + 1 << " step=" << step << ' ';
    train_metrics.Print("train");
    validation_metrics.Print("validation");
    std::cout << '\n';
  }
  const std::chrono::duration<double> elapsed =
      std::chrono::steady_clock::now() - start;
  std::cout << "fit_seconds=" << elapsed.count() << '\n';
}

void Train(const Options& options, const Dataset& data) {
  if (options.validation >= data.Size()) {
    throw InputError("validation split leaves no training examples");
  }
  auto train = Indices(data.Size());
  if (options.shuffle && options.validation != 0) {
    std::mt19937 split_rng(options.seed);
    std::shuffle(train.begin(), train.end(), split_rng);
  }
  auto split = train.end() - options.validation;
  const std::vector<std::size_t> validation(split, train.end());
  train.erase(split, train.end());
  if (!options.validation_indices.empty()) {
    WriteIndices(options.validation_indices, validation);
  }
  Model model(options.batch, options.seed);
  if (!options.initial.empty()) {
    WriteCheckpoint(options.initial, model.Weights());
  }
  Batches batches(model, data, options);
  Fit(batches, train, validation, options);
  WriteCheckpoint(options.output, model.Weights());
}

void Evaluate(const Options& options, const Dataset& data,
              const fs::path& checkpoint) {
  const auto weights = ReadCheckpoint(checkpoint, Model::WeightCount());
  Model model(options.batch, options.seed);
  model.LoadWeights(weights);
  Batches batches(model, data, options);
  const auto order = Indices(data.Size());
  std::vector<int> predictions(order.size());
  const auto metrics = batches.Evaluate(order, predictions.data());
  std::vector<int> labels(order.size());
  for (auto index : order) {
    labels[index] = data.Label(index);
  }
  const auto indices = ErrorIndices(predictions, labels);
  WritePredictions(options.output, predictions);
  if (!options.errors.empty()) {
    WriteIndices(options.errors, indices);
  }
  metrics.Print("eval");
  std::cout << "errors=" << indices.size() << '\n';
}

void Execute(const Options& options) {
  const auto checkpoint = options.input.parent_path() / "model.ckpt";
  std::vector<fs::path> outputs{options.output};
  std::vector<fs::path> inputs{options.input};
  for (const auto& optional_output :
       {options.initial, options.validation_indices, options.activations,
        options.errors}) {
    if (!optional_output.empty()) {
      outputs.push_back(optional_output);
    }
  }
  if (!options.train) {
    inputs.push_back(checkpoint);
  }
  CheckOutputPaths(outputs, inputs);
  const Dataset data(options.input);
  if (options.train) {
    Train(options, data);
  } else {
    Evaluate(options, data, checkpoint);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    Execute(ParseOptions(argc, argv));
    return 0;
  } catch (const InputError& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
