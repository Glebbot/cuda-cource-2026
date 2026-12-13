#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "mlp.cuh"

namespace {

namespace fs = std::filesystem;
using namespace lab4;

constexpr int max_batch_size = 65536;
constexpr auto checkpoint_magic = "LAB4_MLP_V1";

struct InputError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Options {
  std::string mode = "eval";
  fs::path input, output;
  int batch = 64;
  int steps = 6000;
  float lr = 0.05f;
  std::uint32_t seed = 42;
};

void Help() {
  std::cout
      << "Usage: submission --input FILE --output FILE [--mode train|eval]\n"
         "  train: read x y per line, save weights to --output.\n"
         "         [--batch N (64)] [--steps N (6000)] [--lr F (0.05)] [--seed "
         "N (42)]\n"
         "         --steps 0 saves initial weights for the untrained "
         "baseline.\n"
         "  eval (default): read x per line, load model.ckpt beside --input,\n"
         "                  write one numeric prediction per line.\n"
         "  --help: show this message.\n";
}

template <class T>
T Integer(const std::string& text, const std::string& flag) {
  T value{};
  const auto* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw InputError("invalid value for " + flag);
  }
  return value;
}

std::istringstream Parser(const std::string& line) {
  std::istringstream in(line);
  in.imbue(std::locale::classic());
  return in;
}

float ReadLearningRate(const std::string& value) {
  auto in = Parser(value);
  float lr = 0;
  std::string extra;
  if (!(in >> lr) || !std::isfinite(lr) || lr <= 0 || in >> extra) {
    throw InputError("invalid value for --lr");
  }
  return lr;
}

void SetTrainingOption(Options& options, const std::string& flag,
                       const std::string& value) {
  if (flag == "--batch") {
    options.batch = Integer<int>(value, flag);
  } else if (flag == "--steps") {
    options.steps = Integer<int>(value, flag);
  } else if (flag == "--seed") {
    options.seed = Integer<std::uint32_t>(value, flag);
  } else if (flag == "--lr") {
    options.lr = ReadLearningRate(value);
  } else {
    throw InputError("unknown option " + flag);
  }
}

void ValidateOptions(const Options& options, bool train_flags) {
  if (options.input.empty() || options.output.empty()) {
    throw InputError("--input and --output are required");
  }
  if (options.mode != "train" && (options.mode != "eval" || train_flags)) {
    throw InputError("invalid mode or training options used in eval");
  }
  if (options.batch < 1 || options.batch > max_batch_size ||
      options.steps < 0) {
    throw InputError("invalid batch size or step count");
  }
}

Options Parse(int argc, char** argv) {
  Options options;
  bool train_flags = false;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (++i == argc) {
      throw InputError("missing value for " + flag);
    }
    const std::string value = argv[i];
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--mode") {
      options.mode = value;
    } else {
      SetTrainingOption(options, flag, value);
      train_flags = true;
    }
  }
  ValidateOptions(options, train_flags);
  return options;
}

struct Dataset {
  std::vector<float> x, y;
};

Dataset ReadData(const fs::path& path, bool train) {
  std::ifstream input(path);
  if (!input) {
    throw InputError("cannot read " + path.string());
  }
  Dataset data;
  std::string line;
  while (std::getline(input, line)) {
    auto in = Parser(line);
    float x = 0, y = 0;
    std::string extra;
    if (!(in >> x) || (train && !(in >> y)) || !std::isfinite(x) ||
        !std::isfinite(y) || in >> extra) {
      throw InputError("invalid input at line " +
                       std::to_string(data.x.size() + 1));
    }
    data.x.push_back(x / pi);
    if (train) {
      data.y.push_back(y);
    }
  }
  if (!input.eof() || data.x.empty()) {
    throw InputError("input is empty or could not be read");
  }
  return data;
}

Params Load(const fs::path& path) {
  std::error_code error;
  const auto bytes = fs::file_size(path, error);
  if (error || bytes == 0 || bytes > 1024 * 1024) {
    throw InputError("missing, empty or oversized checkpoint: " +
                     path.string());
  }
  std::ifstream in(path);
  in.imbue(std::locale::classic());
  std::string magic;
  if (!(in >> magic) || magic != checkpoint_magic) {
    throw InputError("invalid checkpoint header");
  }
  Params params;
  for (float& value : params) {
    if (!(in >> value) || !std::isfinite(value)) {
      throw InputError("invalid checkpoint weights");
    }
  }
  if (in >> magic || !in.eof() || in.bad()) {
    throw InputError("invalid checkpoint trailer");
  }
  return params;
}

std::ofstream OpenOutput(const fs::path& path) {
  std::ofstream out(path);
  out.imbue(std::locale::classic());
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << std::setprecision(std::numeric_limits<float>::max_digits10);
  return out;
}

void Save(const fs::path& path, const Params& params) {
  if (!std::all_of(params.begin(), params.end(),
                   [](float v) { return std::isfinite(v); })) {
    throw std::runtime_error("training produced non-finite weights");
  }
  auto out = OpenOutput(path);
  out << checkpoint_magic << '\n';
  for (float value : params) {
    out << value << '\n';
  }
  out.close();
}

Dataset ShuffleSamples(const Dataset& data, std::mt19937& rng) {
  const auto count = data.x.size();
  std::vector<std::size_t> order(count);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::shuffle(order.begin(), order.end(), rng);
  Dataset shuffled{std::vector<float>(count), std::vector<float>(count)};
  for (std::size_t i = 0; i < count; ++i) {
    shuffled.x[i] = data.x[order[i]];
    shuffled.y[i] = data.y[order[i]];
  }
  return shuffled;
}

struct TrainingResult {
  std::uint64_t examples;
  float loss;
};

TrainingResult RunTraining(Mlp& model, const Dataset& data, std::size_t batch,
                           std::mt19937& rng, const Options& options) {
  const auto count = data.x.size();
  std::vector<std::size_t> order(1 + (count - 1) / batch);
  std::iota(order.begin(), order.end(), std::size_t{0});
  Buffer dx(count), dy(count);
  CopyToDevice(dx.Data(), data.x.data(), count, model.GetStream());
  CopyToDevice(dy.Data(), data.y.data(), count, model.GetStream());
  const float* device_loss = nullptr;
  int steps = 0;
  std::uint64_t examples = 0;
  while (steps < options.steps) {
    std::shuffle(order.begin(), order.end(), rng);
    for (auto index : order) {
      const auto offset = index * batch;
      const int size = static_cast<int>(std::min(batch, count - offset));
      device_loss =
          model.Step(dx.Data() + offset, dy.Data() + offset, size, options.lr);
      examples += size;
      if (++steps == options.steps) {
        break;
      }
    }
  }
  float loss = 0.0f;
  CopyToHost(&loss, device_loss, 1, model.GetStream());
  if (!std::isfinite(loss)) {
    throw std::runtime_error("training produced non-finite loss");
  }
  return {examples, loss};
}

void Train(const Options& options) {
  const auto data = ReadData(options.input, true);
  const auto params = InitialWeights(options.seed);
  if (options.steps == 0) {
    Save(options.output, params);
    return;
  }
  std::mt19937 rng(options.seed);
  const auto shuffled = ShuffleSamples(data, rng);
  const auto batch = std::min<std::size_t>(options.batch, shuffled.x.size());
  Mlp model(static_cast<int>(batch), params);
  const auto result = RunTraining(model, shuffled, batch, rng, options);
  Save(options.output, model.Weights());
  std::cout << "updates=" << options.steps << " examples=" << result.examples
            << " last_batch_mse=" << result.loss << '\n';
}

void Eval(const Options& options) {
  const auto data = ReadData(options.input, false);
  const auto checkpoint = options.input.parent_path() / "model.ckpt";
  const auto params = Load(checkpoint);
  // Never truncate the checkpoint, including when --output aliases it.
  std::error_code error;
  const bool aliases = fs::equivalent(options.output, checkpoint, error);
  if (aliases) {
    throw InputError("--output must not overwrite model.ckpt in eval");
  }
  const auto batch = std::min<std::size_t>(4096, data.x.size());
  Mlp model(static_cast<int>(batch), params);
  Buffer dx(batch);
  std::vector<float> pred(batch);
  auto out = OpenOutput(options.output);
  for (std::size_t offset = 0; offset < data.x.size(); offset += batch) {
    const auto size = std::min(batch, data.x.size() - offset);
    CopyToDevice(dx.Data(), data.x.data() + offset, size, model.GetStream());
    const auto* result = model.Forward(dx.Data(), static_cast<int>(size));
    CopyToHost(pred.data(), result, size, model.GetStream());
    for (std::size_t i = 0; i < size; ++i) {
      if (!std::isfinite(pred[i])) {
        throw std::runtime_error("evaluation produced a non-finite value");
      }
      out << pred[i] << '\n';
    }
  }
  out.close();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      Help();
      return 0;
    }
    const auto options = Parse(argc, argv);
    if (options.mode == "train") {
      Train(options);
    } else {
      Eval(options);
    }
  } catch (const InputError& e) {
    std::cerr << e.what() << '\n';
    return 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
