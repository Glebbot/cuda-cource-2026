#include "cli.h"

#include <charconv>
#include <cmath>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <system_error>

#include "io.h"

namespace {

template <class Number>
Number ParseNumber(std::string_view text, std::string_view key) {
  Number value{};
  const auto* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    throw InputError("invalid value for " + std::string(key));
  }
  return value;
}

void ParseGeneral(Options& options, std::string_view key,
                  std::string_view value) {
  if (key == "--input") {
    options.input = value;
  } else if (key == "--output") {
    options.output = value;
  } else if (key == "--mode" && (value == "train" || value == "eval")) {
    options.train = value == "train";
  } else if (key == "--batch-size") {
    options.batch = ParseNumber<int>(value, key);
  } else if (key == "--errors") {
    options.errors = value;
  } else {
    throw InputError("invalid option or value: " + std::string(key));
  }
}

void ParseValue(Options& options, std::string_view key,
                std::string_view value) {
  if (value.empty() || value.substr(0, 2) == "--") {
    throw InputError("missing value for " + std::string(key));
  }
  if (key == "--epochs") {
    options.epochs = ParseNumber<std::size_t>(value, key);
  } else if (key == "--steps") {
    options.steps = ParseNumber<std::size_t>(value, key);
  } else if (key == "--validation") {
    options.validation = ParseNumber<std::size_t>(value, key);
  } else if (key == "--seed") {
    options.seed = ParseNumber<unsigned>(value, key);
  } else if (key == "--lr") {
    options.learning_rate = ParseNumber<float>(value, key);
  } else if (key == "--dump-validation") {
    options.validation_indices = value;
  } else if (key == "--dump-activations") {
    options.activations = value;
  } else if (key == "--dump-initial") {
    options.initial = value;
  } else {
    ParseGeneral(options, key, value);
  }
}

void CheckMode(const Options& options, const std::set<std::string_view>& seen) {
  if (options.train && !options.errors.empty()) {
    throw InputError("--errors is only available in eval mode");
  }
  if (!options.train) {
    for (auto key : {"--epochs", "--steps", "--seed", "--lr", "--validation",
                     "--dump-initial", "--dump-validation",
                     "--dump-activations", "--no-shuffle"}) {
      if (seen.count(key) != 0) {
        throw InputError("training option in eval mode: " + std::string(key));
      }
    }
  }
}

void CheckOptions(const Options& options,
                  const std::set<std::string_view>& seen) {
  if (options.input.empty() || options.output.empty()) {
    throw InputError("--input and --output are required");
  }
  if (options.batch < 1 || options.batch > 128) {
    throw InputError("--batch-size must be in [1, 128]");
  }
  if (options.steps == 0 ||
      (seen.count("--epochs") != 0 && options.epochs == 0)) {
    throw InputError("--steps and --epochs must be positive");
  }
  if (seen.count("--epochs") != 0 && seen.count("--steps") != 0) {
    throw InputError("--epochs and --steps are mutually exclusive");
  }
  if (!std::isfinite(options.learning_rate) || options.learning_rate <= 0.0f) {
    throw InputError("--lr must be positive and finite");
  }
  CheckMode(options, seen);
}

}  // namespace

Options ParseOptions(int argc, char** argv) {
  Options options;
  std::set<std::string_view> seen;
  for (int i = 1; i < argc; ++i) {
    const std::string_view key = argv[i];
    if (!seen.insert(key).second) {
      throw InputError("duplicate option: " + std::string(key));
    }
    if (key == "--no-shuffle") {
      options.shuffle = false;
    } else if (i + 1 < argc) {
      ParseValue(options, key, argv[++i]);
    } else {
      throw InputError("missing value or unknown option: " + std::string(key));
    }
  }
  CheckOptions(options, seen);
  return options;
}

void PrintHelp() {
  std::cout
      << R"(Usage: submission --input FILE --output FILE [--mode train|eval]
Input: local CIFAR-100 BIN, 3074 bytes per record (coarse, fine, planar RGB).
train: fit from scratch; output is a binary FP32 checkpoint (normally model.ckpt).
eval (default): load model.ckpt next to input; output one class 0-99 per line.
Both modes: --batch-size N (default 16, maximum 128).
Eval only: --errors FILE (separate list of zero-based error indices).
Train only: --epochs N or --steps N (default 768 steps), --validation N
(default 0), --seed N (42), --lr X (0.03), --no-shuffle,
--dump-initial FILE (starting weights), --dump-validation FILE (indices),
--dump-activations FILE (first training batch, raw little-endian FP32).
Run --help by itself to show this help.
)";
}
