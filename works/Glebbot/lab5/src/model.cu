#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include "model.h"
#ifndef LAB5_CUDNN_BIAS_BACKWARD
#include <cub/block/block_reduce.cuh>
#endif
#ifdef LAB5_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

#include "ops.h"

namespace {

constexpr int kKernelSize = 3;
constexpr int kClassCount = 100;
constexpr int kFlatFeatures = 64 * 4 * 4;
constexpr int kNormFeatures = 128;
constexpr int kThreads = 128;
constexpr float kMomentum = 0.9f;
constexpr float kOne = 1.0f;
constexpr float kZero = 0.0f;
constexpr std::size_t kWorkspaceLimit = 16 * 1024 * 1024;

struct ConvSpec {
  int in;
  int out;
  int side;
  bool pool;

  constexpr int InputSize() const { return in * side * side; }
  constexpr int OutputSize() const { return out * side * side; }
  constexpr int PoolSize() const { return OutputSize() / 4; }
  constexpr int FanIn() const { return in * kKernelSize * kKernelSize; }
};

struct LinearSpec {
  int in;
  int out;
};

constexpr ConvSpec kConv[] = {{3, 16, 32, true},
                              {16, 32, 16, true},
                              {32, 48, 8, false},
                              {48, 48, 8, false},
                              {48, 64, 8, true}};
constexpr LinearSpec kLinear[] = {
    {kFlatFeatures, kNormFeatures}, {kNormFeatures, 64}, {64, kClassCount}};
constexpr int kConvCount = sizeof(kConv) / sizeof(kConv[0]);
constexpr int kLinearCount = sizeof(kLinear) / sizeof(kLinear[0]);
constexpr int kLargestSample = kConv[0].OutputSize();

struct ParamPair {
  std::size_t weight;
  std::size_t bias;
};

struct ParamLayout {
  std::array<ParamPair, kConvCount> conv{};
  std::array<ParamPair, kLinearCount> linear{};
  ParamPair norm{};
  std::size_t count = 0;

  constexpr ParamPair Append(int weights, int biases) {
    const ParamPair result{count, count + weights};
    count += weights + biases;
    return result;
  }
};

constexpr ParamLayout MakeLayout() {
  ParamLayout layout;
  for (int i = 0; i < kConvCount; ++i) {
    layout.conv[i] =
        layout.Append(kConv[i].FanIn() * kConv[i].out, kConv[i].out);
  }
  for (int i = 0; i < kLinearCount; ++i) {
    layout.linear[i] =
        layout.Append(kLinear[i].in * kLinear[i].out, kLinear[i].out);
    if (i == 0) {
      layout.norm = layout.Append(kNormFeatures, kNormFeatures);
    }
  }
  return layout;
}

constexpr ParamLayout kParams = MakeLayout();

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void CheckDnn(cudnnStatus_t status, const char* operation) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudnnGetErrorString(status));
  }
}

void CheckBlas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

class ProfileRange {
 public:
  explicit ProfileRange([[maybe_unused]] const char* label) {
#ifdef LAB5_NVTX
    nvtxRangePushA(label);
#endif
  }

  ~ProfileRange() {
#ifdef LAB5_NVTX
    nvtxRangePop();
#endif
  }

  ProfileRange(const ProfileRange&) = delete;
  ProfileRange& operator=(const ProfileRange&) = delete;
};

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { Allocate(count); }
  ~DeviceBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void Allocate(std::size_t count) {
    CheckCuda(cudaMalloc(&data_, count * sizeof(T)), "cudaMalloc model buffer");
  }

  T* Data() const { return data_; }

 private:
  T* data_ = nullptr;
};

template <typename T, auto Create, auto Destroy>
class DnnResource {
 public:
  DnnResource() { CheckDnn(Create(&resource_), "create cuDNN resource"); }
  ~DnnResource() { Destroy(resource_); }

  DnnResource(const DnnResource&) = delete;
  DnnResource& operator=(const DnnResource&) = delete;

  operator T() const { return resource_; }

 private:
  T resource_ = nullptr;
};

using DnnHandle = DnnResource<cudnnHandle_t, cudnnCreate, cudnnDestroy>;
using Tensor = DnnResource<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
                           cudnnDestroyTensorDescriptor>;
using Filter = DnnResource<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor,
                           cudnnDestroyFilterDescriptor>;
using Convolution =
    DnnResource<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor,
                cudnnDestroyConvolutionDescriptor>;
using Pooling =
    DnnResource<cudnnPoolingDescriptor_t, cudnnCreatePoolingDescriptor,
                cudnnDestroyPoolingDescriptor>;
using Activation =
    DnnResource<cudnnActivationDescriptor_t, cudnnCreateActivationDescriptor,
                cudnnDestroyActivationDescriptor>;

class BlasHandle {
 public:
  BlasHandle() { CheckBlas(cublasCreate(&handle_), "cublasCreate"); }
  ~BlasHandle() { cublasDestroy(handle_); }

  BlasHandle(const BlasHandle&) = delete;
  BlasHandle& operator=(const BlasHandle&) = delete;

  operator cublasHandle_t() const { return handle_; }

 private:
  cublasHandle_t handle_ = nullptr;
};

void SetTensor(const Tensor& tensor, int count, int channels, int side) {
  CheckDnn(
      cudnnSetTensor4dDescriptor(tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                 count, channels, side, side),
      "cudnnSetTensor4dDescriptor");
}

void ReluForward(cudnnHandle_t dnn, const Activation& relu,
                 const Tensor& tensor, float* value) {
  CheckDnn(cudnnActivationForward(dnn, relu, &kOne, tensor, value, &kZero,
                                  tensor, value),
           "cudnnActivationForward");
}

class GradientBuffers {
 public:
  explicit GradientBuffers(int max_batch) {
    for (auto& buffer : buffers_) {
      buffer.Allocate(static_cast<std::size_t>(max_batch) * kLargestSample);
    }
  }

  float* Current() const { return buffers_[current_].Data(); }
  float* Next() const { return buffers_[1 - current_].Data(); }
  void Advance() { current_ = 1 - current_; }

 private:
  DeviceBuffer<float> buffers_[2];
  int current_ = 0;
};

void ReluBackward(cudnnHandle_t dnn, const Activation& relu,
                  const Tensor& tensor, const float* value,
                  GradientBuffers& gradient) {
  // ReLU's derivative depends only on the sign, which its output retains
  // wherever nonzero.
  CheckDnn(cudnnActivationBackward(dnn, relu, &kOne, tensor, value, tensor,
                                   gradient.Current(), tensor, value, &kZero,
                                   tensor, gradient.Next()),
           "cudnnActivationBackward");
  gradient.Advance();
}

template <typename Algo>
struct ConvPlan {
  Algo algo{};
  std::size_t workspace_bytes = 0;
};

template <typename Perf, typename Query>
auto SelectPlan(const Perf* choices, int length, Query query_workspace,
                const char* operation) {
  for (int i = 0; i < length; ++i) {
    const auto& choice = choices[i];
    if (choice.status != CUDNN_STATUS_SUCCESS ||
        (choice.mathType != CUDNN_FMA_MATH &&
         choice.mathType != CUDNN_DEFAULT_MATH)) {
      continue;
    }
    // Query with the actual FP32/FMA descriptor, even for an entry marked
    // DEFAULT_MATH.
    std::size_t bytes = 0;
    if (query_workspace(choice.algo, &bytes) == CUDNN_STATUS_SUCCESS &&
        bytes <= kWorkspaceLimit) {
      return ConvPlan<decltype(choice.algo)>{choice.algo, bytes};
    }
  }
  throw std::runtime_error(std::string(operation) +
                           ": no FP32 algorithm within workspace limit");
}

#ifndef LAB5_CUDNN_BIAS_BACKWARD
constexpr int kBiasParts = 8;

template <int Plane>
__global__ void ConvBiasPartials(const float* dy, int count, int channels,
                                 float* partials) {
  const int part = blockIdx.x;
  const int channel = blockIdx.y;
  int pixel = part * kThreads + threadIdx.x;
  float sum = 0.0f;
  // Visit contiguous positions of this channel across the batch (NCHW).
  for (; pixel < count * Plane; pixel += kBiasParts * kThreads) {
    const int image = pixel / Plane;
    sum += dy[(image * channels + channel) * Plane + pixel % Plane];
  }
  using Reduction = cub::BlockReduce<float, kThreads>;
  __shared__ typename Reduction::TempStorage scratch;
  const float subtotal = Reduction(scratch).Sum(sum);
  if (threadIdx.x == 0) {
    partials[channel * kBiasParts + part] = subtotal;
  }
}

__global__ void ConvBiasFinalize(const float* partials, int channels,
                                 float* dbias) {
  const int channel = blockIdx.x * kThreads + threadIdx.x;
  if (channel < channels) {
    float sum = 0.0f;
    for (int part = 0; part < kBiasParts; ++part) {
      sum += partials[channel * kBiasParts + part];
    }
    dbias[channel] = sum;
  }
}

void LaunchConvBiasReduction(const float* dy, int count, const ConvSpec& spec,
                             float* partials, float* dbias) {
  const dim3 grid(kBiasParts, spec.out);
  switch (spec.side) {
    case 32:
      ConvBiasPartials<32 * 32>
          <<<grid, kThreads>>>(dy, count, spec.out, partials);
      break;
    case 16:
      ConvBiasPartials<16 * 16>
          <<<grid, kThreads>>>(dy, count, spec.out, partials);
      break;
    case 8:
      ConvBiasPartials<8 * 8>
          <<<grid, kThreads>>>(dy, count, spec.out, partials);
      break;
    default:
      throw std::logic_error(
          "unsupported convolution shape for bias reduction");
  }
  CheckCuda(cudaGetLastError(), "ConvBiasPartials launch");
  const int blocks = (spec.out + kThreads - 1) / kThreads;
  ConvBiasFinalize<<<blocks, kThreads>>>(partials, spec.out, dbias);
  CheckCuda(cudaGetLastError(), "ConvBiasFinalize launch");
}
#endif

class ConvLayer {
 public:
  void Initialize(const ConvSpec& spec, int max_batch) {
    const auto capacity = static_cast<std::size_t>(max_batch);
    output_.Allocate(capacity * spec.OutputSize());
    SetTensor(bias_desc_, 1, spec.out, 1);
    SetConvolution(spec);
    if (spec.pool) {
      pool_output_.Allocate(capacity * spec.PoolSize());
      CheckDnn(
          cudnnSetPooling2dDescriptor(pool_desc_, CUDNN_POOLING_MAX,
                                      CUDNN_PROPAGATE_NAN, 2, 2, 0, 0, 2, 2),
          "cudnnSetPooling2dDescriptor");
    }
  }

  void ConfigureBatch(cudnnHandle_t dnn, const ConvSpec& spec, int count) {
    SetTensor(input_desc_, count, spec.in, spec.side);
    SetTensor(output_desc_, count, spec.out, spec.side);
    if (spec.pool) {
      SetTensor(pool_output_desc_, count, spec.out, spec.side / 2);
    }
    cudnnConvolutionFwdAlgoPerf_t choices[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
    int length = 0;
    CheckDnn(cudnnGetConvolutionForwardAlgorithm_v7(
                 dnn, input_desc_, filter_desc_, conv_desc_, output_desc_,
                 CUDNN_CONVOLUTION_FWD_ALGO_COUNT, &length, choices),
             "cudnnGetConvolutionForwardAlgorithm_v7");
    const auto query = [&](cudnnConvolutionFwdAlgo_t algo, std::size_t* bytes) {
      return cudnnGetConvolutionForwardWorkspaceSize(dnn, input_desc_,
                                                     filter_desc_, conv_desc_,
                                                     output_desc_, algo, bytes);
    };
    forward_ = SelectPlan(choices, length, query, "convolution forward");
  }

  void ConfigureBackward(cudnnHandle_t dnn, bool need_input_gradient) {
    cudnnConvolutionBwdFilterAlgoPerf_t
        choices[CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT];
    int length = 0;
    CheckDnn(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
                 dnn, input_desc_, output_desc_, conv_desc_, filter_desc_,
                 CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT, &length, choices),
             "cudnnGetConvolutionBackwardFilterAlgorithm_v7");
    const auto query = [&](cudnnConvolutionBwdFilterAlgo_t algo,
                           std::size_t* bytes) {
      return cudnnGetConvolutionBackwardFilterWorkspaceSize(
          dnn, input_desc_, output_desc_, conv_desc_, filter_desc_, algo,
          bytes);
    };
    filter_ = SelectPlan(choices, length, query, "convolution backward filter");
    if (need_input_gradient) {
      ConfigureDataBackward(dnn);
    }
  }

  void Forward(cudnnHandle_t dnn, const Activation& relu, const float* input,
               const float* weights, ParamPair params, void* workspace) {
    CheckDnn(cudnnConvolutionForward(dnn, &kOne, input_desc_, input,
                                     filter_desc_, weights + params.weight,
                                     conv_desc_, forward_.algo, workspace,
                                     forward_.workspace_bytes, &kZero,
                                     output_desc_, output_.Data()),
             "cudnnConvolutionForward");
    CheckDnn(cudnnAddTensor(dnn, &kOne, bias_desc_, weights + params.bias,
                            &kOne, output_desc_, output_.Data()),
             "cudnnAddTensor");
    ReluForward(dnn, relu, output_desc_, output_.Data());
    if (pool_output_.Data() != nullptr) {
      CheckDnn(cudnnPoolingForward(dnn, pool_desc_, &kOne, output_desc_,
                                   output_.Data(), &kZero, pool_output_desc_,
                                   pool_output_.Data()),
               "cudnnPoolingForward");
    }
  }

  void Backward(cudnnHandle_t dnn, const Activation& relu,
                GradientBuffers& gradient) {
    if (pool_output_.Data() != nullptr) {
      CheckDnn(
          cudnnPoolingBackward(dnn, pool_desc_, &kOne, pool_output_desc_,
                               pool_output_.Data(), pool_output_desc_,
                               gradient.Current(), output_desc_, output_.Data(),
                               &kZero, output_desc_, gradient.Next()),
          "cudnnPoolingBackward");
      gradient.Advance();
    }
    ReluBackward(dnn, relu, output_desc_, output_.Data(), gradient);
  }

  void BiasGradient([[maybe_unused]] cudnnHandle_t dnn, const float* dy,
                    float* dbias, [[maybe_unused]] const ConvSpec& spec,
                    [[maybe_unused]] int count,
                    [[maybe_unused]] void* workspace) const {
#ifdef LAB5_CUDNN_BIAS_BACKWARD
    CheckDnn(cudnnConvolutionBackwardBias(dnn, &kOne, output_desc_, dy, &kZero,
                                          bias_desc_, dbias),
             "cudnnConvolutionBackwardBias");
#else
    // The following backward operations reuse this workspace on the same
    // stream.
    LaunchConvBiasReduction(dy, count, spec, static_cast<float*>(workspace),
                            dbias);
#endif
  }

  void FilterGradient(cudnnHandle_t dnn, const float* input, const float* dy,
                      float* dw, void* workspace) const {
    CheckDnn(cudnnConvolutionBackwardFilter(
                 dnn, &kOne, input_desc_, input, output_desc_, dy, conv_desc_,
                 filter_.algo, workspace, filter_.workspace_bytes, &kZero,
                 filter_desc_, dw),
             "cudnnConvolutionBackwardFilter");
  }

  void InputGradient(cudnnHandle_t dnn, const float* weight,
                     GradientBuffers& gradient, void* workspace) const {
    CheckDnn(cudnnConvolutionBackwardData(
                 dnn, &kOne, filter_desc_, weight, output_desc_,
                 gradient.Current(), conv_desc_, data_.algo, workspace,
                 data_.workspace_bytes, &kZero, input_desc_, gradient.Next()),
             "cudnnConvolutionBackwardData");
    gradient.Advance();
  }

  const float* Output() const {
    return pool_output_.Data() != nullptr ? pool_output_.Data()
                                          : output_.Data();
  }

 private:
  void SetConvolution(const ConvSpec& spec) {
    CheckDnn(cudnnSetFilter4dDescriptor(filter_desc_, CUDNN_DATA_FLOAT,
                                        CUDNN_TENSOR_NCHW, spec.out, spec.in,
                                        kKernelSize, kKernelSize),
             "cudnnSetFilter4dDescriptor");
    CheckDnn(cudnnSetConvolution2dDescriptor(conv_desc_, 1, 1, 1, 1, 1, 1,
                                             CUDNN_CROSS_CORRELATION,
                                             CUDNN_DATA_FLOAT),
             "cudnnSetConvolution2dDescriptor");
    CheckDnn(cudnnSetConvolutionMathType(conv_desc_, CUDNN_FMA_MATH),
             "cudnnSetConvolutionMathType");
  }

  void ConfigureDataBackward(cudnnHandle_t dnn) {
    cudnnConvolutionBwdDataAlgoPerf_t
        choices[CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT];
    int length = 0;
    CheckDnn(cudnnGetConvolutionBackwardDataAlgorithm_v7(
                 dnn, filter_desc_, output_desc_, conv_desc_, input_desc_,
                 CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT, &length, choices),
             "cudnnGetConvolutionBackwardDataAlgorithm_v7");
    const auto query = [&](cudnnConvolutionBwdDataAlgo_t algo,
                           std::size_t* bytes) {
      return cudnnGetConvolutionBackwardDataWorkspaceSize(
          dnn, filter_desc_, output_desc_, conv_desc_, input_desc_, algo,
          bytes);
    };
    data_ = SelectPlan(choices, length, query, "convolution backward data");
  }

  Tensor input_desc_;
  Tensor output_desc_;
  Tensor pool_output_desc_;
  Tensor bias_desc_;
  Filter filter_desc_;
  Convolution conv_desc_;
  Pooling pool_desc_;
  DeviceBuffer<float> output_;
  DeviceBuffer<float> pool_output_;
  ConvPlan<cudnnConvolutionFwdAlgo_t> forward_;
  ConvPlan<cudnnConvolutionBwdFilterAlgo_t> filter_;
  ConvPlan<cudnnConvolutionBwdDataAlgo_t> data_;
};

__global__ void AddLinearBias(float* output, const float* bias, int size,
                              int cols) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) {
    output[index] += bias[index % cols];
  }
}

__global__ void LinearBiasGradient(const float* dy, float* dbias, int rows,
                                   int cols) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < cols) {
    float sum = 0.0f;
    for (int row = 0; row < rows; ++row) {
      sum += dy[row * cols + col];
    }
    dbias[col] = sum;
  }
}

__global__ void MomentumStep(float* weights, const float* gradients,
                             float* velocity, int size, float learning_rate) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < size) {
    const float updated = kMomentum * velocity[index] + gradients[index];
    velocity[index] = updated;
    weights[index] -= learning_rate * updated;
  }
}

__global__ void Argmax(const float* logits, int* predictions, int count) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < count) {
    const float* values = logits + row * kClassCount;
    int best = 0;
    for (int col = 1; col < kClassCount; ++col) {
      if (values[col] > values[best]) {
        best = col;
      }
    }
    predictions[row] = best;
  }
}

int Blocks(int size) { return size / kThreads + (size % kThreads != 0); }

void LinearForward(cublasHandle_t blas, LinearSpec spec, int count,
                   const float* input, const float* weights, ParamPair params,
                   float* output) {
  // Row-major X[N,I] and W[O,I] appear to cuBLAS as column-major I-by-N and
  // I-by-O.
  CheckBlas(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, spec.out, count,
                        spec.in, &kOne, weights + params.weight, spec.in, input,
                        spec.in, &kZero, output, spec.out),
            "cublasSgemm linear forward");
  const int size = count * spec.out;
  AddLinearBias<<<Blocks(size), kThreads>>>(output, weights + params.bias, size,
                                            spec.out);
  CheckCuda(cudaGetLastError(), "AddLinearBias launch");
}

void LinearBackward(cublasHandle_t blas, LinearSpec spec, int count,
                    const float* input, const float* weights, ParamPair params,
                    float* gradients, GradientBuffers& gradient) {
  const float* dy = gradient.Current();
  CheckBlas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, spec.in, spec.out,
                        count, &kOne, input, spec.in, dy, spec.out, &kZero,
                        gradients + params.weight, spec.in),
            "cublasSgemm linear backward weight");
  LinearBiasGradient<<<Blocks(spec.out), kThreads>>>(
      dy, gradients + params.bias, count, spec.out);
  CheckCuda(cudaGetLastError(), "LinearBiasGradient launch");
  CheckBlas(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, spec.in, count,
                        spec.out, &kOne, weights + params.weight, spec.in, dy,
                        spec.out, &kZero, gradient.Next(), spec.in),
            "cublasSgemm linear backward input");
  gradient.Advance();
}

void InitializeWeightBlock(float* weight, int fan_in, int fan_out,
                           std::mt19937& random) {
  std::normal_distribution<float> normal(0.0f, std::sqrt(2.0f / fan_in));
  for (int i = 0; i < fan_in * fan_out; ++i) {
    weight[i] = normal(random);
  }
}

std::vector<float> InitialWeights(unsigned seed) {
  std::vector<float> weights(kParams.count, 0.0f);
  std::mt19937 random(seed);
  for (int i = 0; i < kConvCount; ++i) {
    InitializeWeightBlock(weights.data() + kParams.conv[i].weight,
                          kConv[i].FanIn(), kConv[i].out, random);
  }
  for (int i = 0; i < kLinearCount; ++i) {
    InitializeWeightBlock(weights.data() + kParams.linear[i].weight,
                          kLinear[i].in, kLinear[i].out, random);
  }
  std::fill_n(weights.data() + kParams.norm.weight, kNormFeatures, 1.0f);
  return weights;
}

template <typename T>
void Upload(T* device, const T* host, std::size_t count) {
  CheckCuda(cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice),
            "model upload");
}

template <typename T>
void Download(T* host, const T* device, std::size_t count) {
  CheckCuda(cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost),
            "model download");
}

int ValidateCapacity(int max_batch) {
  if (max_batch <= 0 || max_batch > INT_MAX / kLargestSample) {
    throw std::invalid_argument("invalid maximum batch size");
  }
  return max_batch;
}

}  // namespace

class Model::Impl {
 public:
  Impl(int max_batch, unsigned seed);

  BatchResult Run(const float* input, const int* labels, int count,
                  int* predictions, float learning_rate);
  std::vector<float> Weights() const { return ReadParameters(weights_.Data()); }
  std::vector<float> Gradients(const float* input, const int* labels,
                               int count);
  std::vector<float> Activations(const float* input, const int* labels,
                                 int count);
  void LoadWeights(const std::vector<float>& weights);

 private:
  void ConfigureBatch(int count, bool training);
  void StageBatch(const float* input, const int* labels, int count,
                  bool training);
  const float* ConvInput(int layer) const;
  void Forward(int count);
  void ComputeLoss(int count, bool training);
  void Backward(int count);
  void BackwardHead(int count);
  void Update(float learning_rate);
  BatchResult ReadResult(const int* labels, int count, int* predictions);
  std::vector<float> ReadParameters(const float* device) const;

  int max_batch_;
  int configured_batch_ = 0;
  bool backward_ready_ = false;
  DnnHandle dnn_;
  BlasHandle blas_;
  Activation relu_;
  std::array<ConvLayer, kConvCount> conv_;
  Tensor first_relu_desc_;
  Tensor second_relu_desc_;
  DeviceBuffer<float> input_;
  DeviceBuffer<int> labels_;
  DeviceBuffer<float> losses_;
  DeviceBuffer<int> predictions_;
  DeviceBuffer<float> weights_{kParams.count};
  DeviceBuffer<float> parameter_gradients_{kParams.count};
  DeviceBuffer<float> velocity_{kParams.count};
  DeviceBuffer<float> linear1_;
  DeviceBuffer<float> norm_output_;
  DeviceBuffer<float> normalized_;
  DeviceBuffer<float> inverse_std_;
  DeviceBuffer<float> linear2_;
  DeviceBuffer<float> logits_;
  DeviceBuffer<unsigned char> workspace_{kWorkspaceLimit};
  GradientBuffers gradient_;
  std::vector<float> host_losses_;
  std::vector<int> host_predictions_;
};

Model::Impl::Impl(int max_batch, unsigned seed)
    : max_batch_(ValidateCapacity(max_batch)),
      input_(static_cast<std::size_t>(max_batch_) * kConv[0].InputSize()),
      labels_(max_batch_),
      losses_(max_batch_),
      predictions_(max_batch_),
      linear1_(static_cast<std::size_t>(max_batch_) * kNormFeatures),
      norm_output_(static_cast<std::size_t>(max_batch_) * kNormFeatures),
      normalized_(static_cast<std::size_t>(max_batch_) * kNormFeatures),
      inverse_std_(max_batch_),
      linear2_(static_cast<std::size_t>(max_batch_) * kLinear[1].out),
      logits_(static_cast<std::size_t>(max_batch_) * kClassCount),
      gradient_(max_batch_),
      host_losses_(max_batch_),
      host_predictions_(max_batch_) {
  CheckDnn(cudnnSetStream(dnn_, nullptr), "cudnnSetStream");
  CheckBlas(cublasSetStream(blas_, nullptr), "cublasSetStream");
  CheckBlas(cublasSetMathMode(blas_, CUBLAS_PEDANTIC_MATH),
            "cublasSetMathMode");
  CheckDnn(cudnnSetActivationDescriptor(relu_, CUDNN_ACTIVATION_RELU,
                                        CUDNN_PROPAGATE_NAN, 0.0),
           "cudnnSetActivationDescriptor");
  for (int i = 0; i < kConvCount; ++i) {
    conv_[i].Initialize(kConv[i], max_batch_);
  }
  LoadWeights(InitialWeights(seed));
}

void Model::Impl::ConfigureBatch(int count, bool training) {
  if (count != configured_batch_) {
    configured_batch_ = 0;
    backward_ready_ = false;
    for (int i = 0; i < kConvCount; ++i) {
      conv_[i].ConfigureBatch(dnn_, kConv[i], count);
    }
    SetTensor(first_relu_desc_, count, kNormFeatures, 1);
    SetTensor(second_relu_desc_, count, kLinear[1].out, 1);
    configured_batch_ = count;
  }
  if (training && !backward_ready_) {
    for (int i = 0; i < kConvCount; ++i) {
      conv_[i].ConfigureBackward(dnn_, i != 0);
    }
    backward_ready_ = true;
  }
}

void Model::Impl::StageBatch(const float* input, const int* labels, int count,
                             bool training) {
  const ProfileRange range("lab5 upload and batch setup");
  if (count < 1 || count > max_batch_ || input == nullptr ||
      labels == nullptr) {
    throw std::invalid_argument("invalid input or batch size");
  }
  if (std::any_of(labels, labels + count, [](int label) {
        return label < 0 || label >= kClassCount;
      })) {
    throw std::invalid_argument("invalid CIFAR-100 fine label");
  }
  ConfigureBatch(count, training);
  Upload(input_.Data(), input,
         static_cast<std::size_t>(count) * kConv[0].InputSize());
  Upload(labels_.Data(), labels, count);
}

const float* Model::Impl::ConvInput(int layer) const {
  return layer == 0 ? input_.Data() : conv_[layer - 1].Output();
}

void Model::Impl::Forward(int count) {
  const ProfileRange range("lab5 forward");
  const float* weights = weights_.Data();
  for (int i = 0; i < kConvCount; ++i) {
    conv_[i].Forward(dnn_, relu_, ConvInput(i), weights, kParams.conv[i],
                     workspace_.Data());
  }
  LinearForward(blas_, kLinear[0], count, conv_.back().Output(), weights,
                kParams.linear[0], linear1_.Data());
  LayerNormForward(linear1_.Data(), weights + kParams.norm.weight,
                   weights + kParams.norm.bias, norm_output_.Data(),
                   normalized_.Data(), inverse_std_.Data(), count,
                   kNormFeatures);
  CheckCuda(cudaGetLastError(), "LayerNormForward launch");
  ReluForward(dnn_, relu_, first_relu_desc_, norm_output_.Data());
  LinearForward(blas_, kLinear[1], count, norm_output_.Data(), weights,
                kParams.linear[1], linear2_.Data());
  ReluForward(dnn_, relu_, second_relu_desc_, linear2_.Data());
  LinearForward(blas_, kLinear[2], count, linear2_.Data(), weights,
                kParams.linear[2], logits_.Data());
}

void Model::Impl::ComputeLoss(int count, bool training) {
  const ProfileRange range("lab5 cross-entropy");
  float* dlogits = training ? gradient_.Current() : nullptr;
  CrossEntropy(logits_.Data(), labels_.Data(), losses_.Data(), dlogits, count);
  CheckCuda(cudaGetLastError(), "CrossEntropy launch");
}

void Model::Impl::BackwardHead(int count) {
  const float* weights = weights_.Data();
  float* grads = parameter_gradients_.Data();
  LinearBackward(blas_, kLinear[2], count, linear2_.Data(), weights,
                 kParams.linear[2], grads, gradient_);
  ReluBackward(dnn_, relu_, second_relu_desc_, linear2_.Data(), gradient_);
  LinearBackward(blas_, kLinear[1], count, norm_output_.Data(), weights,
                 kParams.linear[1], grads, gradient_);
  ReluBackward(dnn_, relu_, first_relu_desc_, norm_output_.Data(), gradient_);
  LayerNormBackward(gradient_.Current(), normalized_.Data(),
                    inverse_std_.Data(), weights + kParams.norm.weight,
                    gradient_.Next(), grads + kParams.norm.weight,
                    grads + kParams.norm.bias, count, kNormFeatures);
  CheckCuda(cudaGetLastError(), "LayerNormBackward launch");
  gradient_.Advance();
  LinearBackward(blas_, kLinear[0], count, conv_.back().Output(), weights,
                 kParams.linear[0], grads, gradient_);
}

void Model::Impl::Backward(int count) {
  const ProfileRange range("lab5 backward");
  // CrossEntropy already differentiates the mean loss for this batch.
  BackwardHead(count);
  for (int i = kConvCount - 1; i >= 0; --i) {
    const auto params = kParams.conv[i];
    conv_[i].Backward(dnn_, relu_, gradient_);
    const float* dy = gradient_.Current();
    float* grads = parameter_gradients_.Data();
    conv_[i].BiasGradient(dnn_, dy, grads + params.bias, kConv[i], count,
                          workspace_.Data());
    conv_[i].FilterGradient(dnn_, ConvInput(i), dy, grads + params.weight,
                            workspace_.Data());
    if (i != 0) {
      conv_[i].InputGradient(dnn_, weights_.Data() + params.weight, gradient_,
                             workspace_.Data());
    }
  }
}

void Model::Impl::Update(float learning_rate) {
  const ProfileRange range("lab5 momentum SGD");
  static_assert(kParams.count <= INT_MAX,
                "momentum update uses int parameter indices");
  constexpr int size = static_cast<int>(kParams.count);
  MomentumStep<<<Blocks(size), kThreads>>>(
      weights_.Data(), parameter_gradients_.Data(), velocity_.Data(), size,
      learning_rate);
  CheckCuda(cudaGetLastError(), "MomentumStep launch");
}

BatchResult Model::Impl::ReadResult(const int* labels, int count,
                                    int* predictions) {
  const ProfileRange range("lab5 batch metrics");
  Download(host_losses_.data(), losses_.Data(), count);
  Download(host_predictions_.data(), predictions_.Data(), count);
  BatchResult result{};
  for (int row = 0; row < count; ++row) {
    result.loss += host_losses_[row];
    result.correct += host_predictions_[row] == labels[row];
  }
  if (predictions != nullptr) {
    std::copy_n(host_predictions_.data(), count, predictions);
  }
  return result;
}

BatchResult Model::Impl::Run(const float* input, const int* labels, int count,
                             int* predictions, float learning_rate) {
  if (!std::isfinite(learning_rate) || learning_rate < 0.0f) {
    throw std::invalid_argument("invalid learning rate");
  }
  if (count == 0) {
    return {};
  }
  const bool training = learning_rate != 0.0f;
  StageBatch(input, labels, count, training);
  Forward(count);
  Argmax<<<Blocks(count), kThreads>>>(logits_.Data(), predictions_.Data(),
                                      count);
  CheckCuda(cudaGetLastError(), "Argmax launch");
  ComputeLoss(count, training);
  if (training) {
    Backward(count);
    Update(learning_rate);
  }
  return ReadResult(labels, count, predictions);
}

std::vector<float> Model::Impl::ReadParameters(const float* device) const {
  std::vector<float> result(kParams.count);
  Download(result.data(), device, result.size());
  return result;
}

std::vector<float> Model::Impl::Gradients(const float* input, const int* labels,
                                          int count) {
  StageBatch(input, labels, count, true);
  Forward(count);
  ComputeLoss(count, true);
  Backward(count);
  return ReadParameters(parameter_gradients_.Data());
}

std::vector<float> Model::Impl::Activations(const float* input,
                                            const int* labels, int count) {
  StageBatch(input, labels, count, false);
  Forward(count);
  std::vector<float> result;
  const auto append = [&](const float* device, int features) {
    const auto offset = result.size();
    const auto size = static_cast<std::size_t>(count) * features;
    result.resize(offset + size);
    Download(result.data() + offset, device, size);
  };
  for (int i = 0; i < kConvCount; ++i) {
    const auto& spec = kConv[i];
    append(conv_[i].Output(), spec.pool ? spec.PoolSize() : spec.OutputSize());
  }
  append(linear1_.Data(), kNormFeatures);
  append(norm_output_.Data(), kNormFeatures);
  append(linear2_.Data(), kLinear[1].out);
  append(logits_.Data(), kClassCount);
  return result;
}

void Model::Impl::LoadWeights(const std::vector<float>& weights) {
  const auto finite = [](float weight) { return std::isfinite(weight); };
  if (weights.size() != kParams.count ||
      !std::all_of(weights.begin(), weights.end(), finite)) {
    throw std::invalid_argument("invalid model weights");
  }
  Upload(weights_.Data(), weights.data(), weights.size());
  CheckCuda(cudaMemset(velocity_.Data(), 0, kParams.count * sizeof(float)),
            "reset SGD momentum");
}

Model::Model(int max_batch, unsigned seed)
    : impl_(std::make_unique<Impl>(max_batch, seed)) {}

Model::~Model() = default;

BatchResult Model::Run(const float* input, const int* labels, int count,
                       int* predictions, float learning_rate) {
  return impl_->Run(input, labels, count, predictions, learning_rate);
}

std::vector<float> Model::Weights() const { return impl_->Weights(); }

void Model::LoadWeights(const std::vector<float>& weights) {
  impl_->LoadWeights(weights);
}

std::size_t Model::WeightCount() { return kParams.count; }

std::vector<float> Model::Gradients(const float* input, const int* labels,
                                    int count) {
  return impl_->Gradients(input, labels, count);
}

std::vector<float> Model::Activations(const float* input, const int* labels,
                                      int count) {
  return impl_->Activations(input, labels, count);
}
