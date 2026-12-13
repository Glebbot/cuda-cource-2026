#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "mlp.cuh"

namespace {

using namespace lab4;
using Clock = std::chrono::steady_clock;
constexpr int sample_count = 4099;
constexpr int warmup_steps = 100;
constexpr float learning_rate = 0.05f;

class Event {
 public:
  Event() { CudaOk(cudaEventCreate(&event_)); }
  ~Event() { cudaEventDestroy(event_); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  operator cudaEvent_t() const { return event_; }

 private:
  cudaEvent_t event_{};
};

struct Sample {
  double gpu_us, wall_us, end_to_end_ms, samples_per_s;
  Params params;
};

Sample Measure(int batch, int steps, bool fused, const std::vector<float>& x,
               const std::vector<float>& y) {
  const Range trial(fused ? "trial.fused" : "trial.split");
  const auto full_start = Clock::now();
  Mlp model(batch, InitialWeights(42));
  Buffer dx(sample_count), dy(sample_count);
  const auto stream = model.GetStream();
  CopyToDevice(dx.Data(), x.data(), x.size(), stream);
  CopyToDevice(dy.Data(), y.data(), y.size(), stream);
  Event start, end;
  const int nbatches = (sample_count + batch - 1) / batch;
  const auto run = [&](int first, int count) {
    std::uint64_t examples = 0;
    for (int s = 0; s < count; ++s) {
      const int offset =
          ((static_cast<std::int64_t>(first) + s) % nbatches) * batch;
      const int size = std::min(batch, sample_count - offset);
      model.Step(dx.Data() + offset, dy.Data() + offset, size, learning_rate,
                 fused);
      examples += size;
    }
    return examples;
  };
  run(0, warmup_steps);
  CudaOk(cudaStreamSynchronize(stream));
  const Range timed("steady");
  const auto wall_start = Clock::now();
  CudaOk(cudaEventRecord(start, stream));
  const auto examples = run(warmup_steps, steps);
  CudaOk(cudaEventRecord(end, stream));
  CudaOk(cudaEventSynchronize(end));
  const double wall_s =
      std::chrono::duration<double>(Clock::now() - wall_start).count();
  float elapsed_ms = 0.0f;
  CudaOk(cudaEventElapsedTime(&elapsed_ms, start, end));
  const auto params = model.Weights();
  const double full_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - full_start)
          .count();
  return {elapsed_ms * 1000.0 / steps, wall_s * 1e6 / steps, full_ms,
          examples / wall_s, params};
}

void Stats(const char* label, std::vector<double> values) {
  std::sort(values.begin(), values.end());
  const auto n = values.size();
  const double median = (values[n / 2] + values[(n - 1) / 2]) / 2;
  std::cout << ' ' << label << '=' << median << '[' << values.front() << ','
            << values.back() << ']';
}

void Report(int batch, bool fused, const std::vector<Sample>& results) {
  std::vector<double> gpu, wall, full, throughput;
  for (const auto& r : results) {
    gpu.push_back(r.gpu_us);
    wall.push_back(r.wall_us);
    full.push_back(r.end_to_end_ms);
    throughput.push_back(r.samples_per_s);
  }
  std::cout << "batch=" << batch << " update=" << (fused ? "fused" : "split");
  Stats("gpu_us/step", gpu);
  Stats("wall_us/step", wall);
  Stats("examples/s", throughput);
  Stats("end_to_end_ms", full);
  std::cout << '\n';
}

void CheckWeights(const Params& split, const Params& fused) {
  for (int p = 0; p < param_count; ++p) {
    const float a = split[p], b = fused[p];
    if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > 1e-5f) {
      throw std::runtime_error("split and fused SGD weights differ");
    }
  }
}

void BenchmarkBatch(int batch, int steps, int repeats,
                    const std::vector<float>& x, const std::vector<float>& y) {
  std::vector<Sample> split, fused;
  for (int i = 0; i < repeats; ++i) {
    if (i % 2 == 0) {
      split.push_back(Measure(batch, steps, false, x, y));
      fused.push_back(Measure(batch, steps, true, x, y));
    } else {
      fused.push_back(Measure(batch, steps, true, x, y));
      split.push_back(Measure(batch, steps, false, x, y));
    }
    CheckWeights(split.back().params, fused.back().params);
  }
  Report(batch, false, split);
  Report(batch, true, fused);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const int steps = argc > 1 ? std::stoi(argv[1]) : 1000;
    const int repeats = argc > 2 ? std::stoi(argv[2]) : 7;
    if (argc > 3 || steps < 1 || repeats < 1) {
      throw std::invalid_argument("usage: lab4_bench [steps>0] [repeats>0]");
    }
    std::vector<float> x(sample_count), y(sample_count);
    for (int i = 0; i < sample_count; ++i) {
      // Visit a permuted grid so each batch covers the interval.
      x[i] = -1.0f + 2.0f * ((i * 193) % sample_count) / (sample_count - 1);
      y[i] = std::sin(pi * x[i]);
    }
    CudaOk(
        cudaFree(nullptr));  // Initialize the CUDA context outside all trials.
    std::cout << std::fixed << std::setprecision(3) << "warmup=" << warmup_steps
              << " steps=" << steps << " repeats=" << repeats
              << " median[min,max]\n";
    for (int batch : {64, 512}) {
      BenchmarkBatch(batch, steps, repeats, x, y);
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
