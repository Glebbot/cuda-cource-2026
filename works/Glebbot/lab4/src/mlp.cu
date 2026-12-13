#include <cublas_v2.h>
#include <cudnn.h>

#include <cmath>
#include <random>
#include <string>

#include "kernels.cuh"
#include "mlp.cuh"

namespace lab4 {
namespace {

void BlasOk(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cuBLAS error " +
                             std::to_string(static_cast<int>(status)));
  }
}

void DnnOk(cudnnStatus_t status) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuDNN: ") +
                             cudnnGetErrorString(status));
  }
}

template <class T, auto Create, auto Destroy, auto Check>
class Handle {
 public:
  Handle() { Check(Create(&value_)); }
  ~Handle() { Destroy(value_); }
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  operator T() const { return value_; }

 private:
  T value_{};
};

constexpr float one = 1.0f;
constexpr float zero = 0.0f;

}  // namespace

Params InitialWeights(std::uint32_t seed) {
  Params params{};
  std::mt19937 rng(seed);
  const float limit = std::sqrt(6.0f / (1 + hidden_size));
  for (int offset : {w1_offset, w2_offset}) {
    for (int i = 0; i < hidden_size; ++i) {
      // Fixed RNG-to-float mapping instead of implementation-defined
      // distributions.
      const float unit = static_cast<float>(rng() >> 8) * (1.0f / 16777216.0f);
      params[offset + i] = (2.0f * unit - 1.0f) * limit;
    }
  }
  return params;
}

struct Mlp::Impl {
  Stream stream;
  Handle<cublasHandle_t, cublasCreate, cublasDestroy, BlasOk> blas;
  Handle<cudnnHandle_t, cudnnCreate, cudnnDestroy, DnnOk> dnn;
  Handle<cudnnActivationDescriptor_t, cudnnCreateActivationDescriptor,
         cudnnDestroyActivationDescriptor, DnnOk>
      activation;
  Handle<cudnnTensorDescriptor_t, cudnnCreateTensorDescriptor,
         cudnnDestroyTensorDescriptor, DnnOk>
      hidden;
  int capacity;
  int descriptor_batch = 0;
  Buffer p{param_count}, g{param_count};
  Buffer z, h, out, dy, dh, dz, squares;
  Reduce reduce;

  Impl(int batch, const Params& params)
      : capacity(batch),
        z(static_cast<std::size_t>(batch) * hidden_size),
        h(static_cast<std::size_t>(batch) * hidden_size),
        out(batch),
        dy(batch),
        dh(static_cast<std::size_t>(batch) * hidden_size),
        dz(static_cast<std::size_t>(batch) * hidden_size),
        squares(batch),
        reduce(batch) {
    BlasOk(cublasSetStream(blas, stream));
    BlasOk(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
    DnnOk(cudnnSetStream(dnn, stream));
    DnnOk(cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_TANH,
                                       CUDNN_PROPAGATE_NAN, 0.0));
    CopyToDevice(p.Data(), params.data(), params.size(), stream);
  }

  void Gemm(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
            const float* a, int lda, const float* b, int ldb, float* c) {
    BlasOk(
        cublasSgemm(blas, ta, tb, m, n, k, &one, a, lda, b, ldb, &zero, c, m));
  }
};

Mlp::Mlp(int capacity, const Params& weights)
    : impl_(std::make_unique<Impl>(capacity, weights)) {}
Mlp::~Mlp() = default;
cudaStream_t Mlp::GetStream() const { return impl_->stream; }

const float* Mlp::Forward(const float* x, int batch) {
  auto& m = *impl_;
  if (batch < 1 || batch > m.capacity) {
    throw std::invalid_argument("invalid batch size");
  }
  const Range range("forward");
  if (batch != m.descriptor_batch) {
    DnnOk(cudnnSetTensor4dDescriptor(m.hidden, CUDNN_TENSOR_NCHW,
                                     CUDNN_DATA_FLOAT, batch, hidden_size, 1,
                                     1));
    m.descriptor_batch = batch;
  }
  const float* p = m.p.Data();
  // [hidden, batch] column-major is [batch, hidden, 1, 1] NCHW in memory.
  m.Gemm(CUBLAS_OP_N, CUBLAS_OP_N, hidden_size, batch, 1, p + w1_offset,
         hidden_size, x, 1, m.z.Data());
  AddBias(m.z.Data(), p + b1_offset, hidden_size, batch, m.stream);
  DnnOk(cudnnActivationForward(m.dnn, m.activation, &one, m.hidden, m.z.Data(),
                               &zero, m.hidden, m.h.Data()));
  m.Gemm(CUBLAS_OP_N, CUBLAS_OP_N, 1, batch, hidden_size, p + w2_offset, 1,
         m.h.Data(), hidden_size, m.out.Data());
  AddBias(m.out.Data(), p + b2_offset, 1, batch, m.stream);
  return m.out.Data();
}

const float* Mlp::Step(const float* x, const float* target, int batch, float lr,
                       bool fused_update) {
  auto& m = *impl_;
  const Range step_range("train.step");
  const float* pred = Forward(x, batch);
  {
    const Range range("loss.map");
    LossMap(pred, target, m.squares.Data(), m.dy.Data(), batch, m.stream);
  }
  const float* loss = nullptr;
  {
    const Range range("loss.reduce");
    loss = m.reduce.Run(m.squares.Data(), batch, 1.0f / batch, m.stream);
  }
  float* p = m.p.Data();
  float* g = m.g.Data();
  {
    const Range range("backward");
    // dW2 = dY H^T, dH = W2^T dY, dW1 = dZ X^T. dY is already averaged.
    m.Gemm(CUBLAS_OP_N, CUBLAS_OP_T, 1, hidden_size, batch, m.dy.Data(), 1,
           m.h.Data(), hidden_size, g + w2_offset);
    SumBias(m.dy.Data(), g + b2_offset, 1, batch, m.stream);
    m.Gemm(CUBLAS_OP_T, CUBLAS_OP_N, hidden_size, batch, 1, p + w2_offset, 1,
           m.dy.Data(), 1, m.dh.Data());
    DnnOk(cudnnActivationBackward(m.dnn, m.activation, &one, m.hidden,
                                  m.h.Data(), m.hidden, m.dh.Data(), m.hidden,
                                  m.z.Data(), &zero, m.hidden, m.dz.Data()));
    m.Gemm(CUBLAS_OP_N, CUBLAS_OP_T, hidden_size, 1, batch, m.dz.Data(),
           hidden_size, x, 1, g + w1_offset);
    SumBias(m.dz.Data(), g + b1_offset, hidden_size, batch, m.stream);
  }
  if (lr != 0.0f) {
    const Range range("sgd");
    if (fused_update) {
      Sgd(p, g, param_count, lr, m.stream);
    } else {
      for (int offset : {w1_offset, b1_offset, w2_offset, b2_offset}) {
        Sgd(p + offset, g + offset, offset == b2_offset ? 1 : hidden_size, lr,
            m.stream);
      }
    }
  }
  return loss;
}

Params Mlp::Weights() const {
  Params result;
  CopyToHost(result.data(), impl_->p.Data(), result.size(), GetStream());
  return result;
}

Params Mlp::Gradients() const {
  Params result;
  CopyToHost(result.data(), impl_->g.Data(), result.size(), GetStream());
  return result;
}

}  // namespace lab4
