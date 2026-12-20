#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>

#include "scan.h"

namespace {

constexpr unsigned int block_threads = 256;
constexpr unsigned int scan_tile_size = 2 * block_threads;

void CheckCuda(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
      throw std::length_error("CUDA buffer size overflows size_t");
    }
    if (count != 0) {
      CheckCuda(cudaMalloc(&data_, count * sizeof(T)));
    }
  }

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  T* Data() const { return data_; }

 private:
  T* data_ = nullptr;
};

std::size_t BlocksFor(std::size_t size) {
  return 1 + (size - 1) / scan_tile_size;
}

unsigned int GridSize(std::size_t size) {
  const std::size_t blocks = BlocksFor(size);
  if (blocks > std::numeric_limits<int>::max()) {
    throw std::length_error("Compaction exceeds the CUDA x grid limit");
  }
  return static_cast<unsigned int>(blocks);
}

__device__ std::size_t Count(int flag) { return flag != 0; }

__device__ std::size_t Count(std::size_t subtotal) { return subtotal; }

// Blelloch exclusive scan of a zero-padded tile, with a separate tile total.
template <typename T>
__global__ void ScanTiles(const T* input, std::size_t* offsets,
                          std::size_t* totals, std::size_t size) {
  __shared__ std::size_t tile[scan_tile_size];
  const unsigned int lane = threadIdx.x;
  const std::size_t first = std::size_t{blockIdx.x} * scan_tile_size + lane;
  const std::size_t second = first + block_threads;
  tile[lane] = first < size ? Count(input[first]) : 0;
  tile[lane + block_threads] = second < size ? Count(input[second]) : 0;
  __syncthreads();

  for (unsigned int stride = 1; stride < scan_tile_size; stride *= 2) {
    const unsigned int i = 2 * stride * (lane + 1) - 1;
    if (i < scan_tile_size) {
      tile[i] += tile[i - stride];
    }
    __syncthreads();
  }
  if (lane == 0) {
    totals[blockIdx.x] = tile[scan_tile_size - 1];
    tile[scan_tile_size - 1] = 0;
  }
  __syncthreads();

  for (unsigned int stride = scan_tile_size / 2; stride > 0; stride /= 2) {
    const unsigned int i = 2 * stride * (lane + 1) - 1;
    if (i < scan_tile_size) {
      const std::size_t left = tile[i - stride];
      tile[i - stride] = tile[i];
      tile[i] += left;
    }
    __syncthreads();
  }
  if (first < size) {
    offsets[first] = tile[lane];
  }
  if (second < size) {
    offsets[second] = tile[lane + block_threads];
  }
}

__global__ void AddTileOffsets(const std::size_t* tile_offsets,
                               std::size_t* offsets, std::size_t size) {
  const std::size_t base = tile_offsets[blockIdx.x];
  const std::size_t first =
      std::size_t{blockIdx.x} * scan_tile_size + threadIdx.x;
  const std::size_t second = first + block_threads;
  if (first < size) {
    offsets[first] += base;
  }
  if (second < size) {
    offsets[second] += base;
  }
}

std::size_t WorkspaceSize(std::size_t size) {
  std::size_t slots = 0;
  for (std::size_t tiles = BlocksFor(size); tiles > 1;
       tiles = BlocksFor(tiles)) {
    slots += 2 * tiles;
  }
  return slots;
}

template <typename T>
void Scan(const T* input, std::size_t* offsets, std::size_t size,
          std::size_t* workspace, std::size_t* total) {
  const unsigned int blocks = GridSize(size);
  if (blocks == 1) {
    ScanTiles<<<1, block_threads>>>(input, offsets, total, size);
    CheckCuda(cudaGetLastError());
    return;
  }
  std::size_t* tile_totals = workspace;
  std::size_t* tile_offsets = tile_totals + blocks;
  ScanTiles<<<blocks, block_threads>>>(input, offsets, tile_totals, size);
  CheckCuda(cudaGetLastError());
  Scan(tile_totals, tile_offsets, blocks, tile_offsets + blocks, total);
  AddTileOffsets<<<blocks, block_threads>>>(tile_offsets, offsets, size);
  CheckCuda(cudaGetLastError());
}

__global__ void MakeErrorMask(const int* predictions, const int* labels,
                              int* mask, std::size_t size) {
  const std::size_t first =
      std::size_t{blockIdx.x} * scan_tile_size + threadIdx.x;
  const std::size_t second = first + block_threads;
  if (first < size) {
    mask[first] = predictions[first] != labels[first];
  }
  if (second < size) {
    mask[second] = predictions[second] != labels[second];
  }
}

__global__ void ScatterIndices(const int* mask, const std::size_t* offsets,
                               std::size_t* indices, std::size_t size) {
  const std::size_t first =
      std::size_t{blockIdx.x} * scan_tile_size + threadIdx.x;
  const std::size_t second = first + block_threads;
  if (first < size && mask[first] != 0) {
    indices[offsets[first]] = first;
  }
  if (second < size && mask[second] != 0) {
    indices[offsets[second]] = second;
  }
}

std::vector<std::size_t> CompactDeviceMask(const int* mask, std::size_t size) {
  const unsigned int blocks = GridSize(size);
  DeviceBuffer<std::size_t> offsets(size);
  DeviceBuffer<std::size_t> workspace(WorkspaceSize(size));
  DeviceBuffer<std::size_t> total(1);
  Scan(mask, offsets.Data(), size, workspace.Data(), total.Data());

  // Read only the final count to size the output; positions stay on the GPU.
  std::size_t count = 0;
  CheckCuda(
      cudaMemcpy(&count, total.Data(), sizeof(count), cudaMemcpyDeviceToHost));
  if (count == 0) {
    return {};
  }
  std::vector<std::size_t> indices(count);
  DeviceBuffer<std::size_t> device_indices(count);
  ScatterIndices<<<blocks, block_threads>>>(mask, offsets.Data(),
                                            device_indices.Data(), size);
  CheckCuda(cudaGetLastError());
  CheckCuda(cudaMemcpy(indices.data(), device_indices.Data(),
                       count * sizeof(std::size_t), cudaMemcpyDeviceToHost));
  return indices;
}

}  // namespace

std::vector<std::size_t> ErrorIndices(const std::vector<int>& predictions,
                                      const std::vector<int>& labels) {
  if (predictions.size() != labels.size()) {
    throw std::invalid_argument(
        "Predictions and labels must have equal lengths");
  }
  if (predictions.empty()) {
    return {};
  }
  const std::size_t size = predictions.size();
  const unsigned int blocks = GridSize(size);
  DeviceBuffer<int> device_predictions(size);
  DeviceBuffer<int> device_labels(size);
  DeviceBuffer<int> mask(size);
  CheckCuda(cudaMemcpy(device_predictions.Data(), predictions.data(),
                       size * sizeof(int), cudaMemcpyHostToDevice));
  CheckCuda(cudaMemcpy(device_labels.Data(), labels.data(), size * sizeof(int),
                       cudaMemcpyHostToDevice));
  MakeErrorMask<<<blocks, block_threads>>>(
      device_predictions.Data(), device_labels.Data(), mask.Data(), size);
  CheckCuda(cudaGetLastError());
  return CompactDeviceMask(mask.Data(), size);
}

std::vector<std::size_t> CompactMask(const std::vector<int>& mask) {
  if (mask.empty()) {
    return {};
  }
  const std::size_t size = mask.size();
  GridSize(size);
  DeviceBuffer<int> device_mask(size);
  CheckCuda(cudaMemcpy(device_mask.Data(), mask.data(), size * sizeof(int),
                       cudaMemcpyHostToDevice));
  return CompactDeviceMask(device_mask.Data(), size);
}
