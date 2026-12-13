cmake_minimum_required(VERSION 3.25)
project(lab4 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
set(CUDNN_ROOT
    ""
    CACHE PATH "cuDNN installation prefix")
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS "${CUDNN_ROOT}" ENV CUDNN_ROOT ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY
  NAMES cudnn cudnn64_9 cudnn64_8
  HINTS "${CUDNN_ROOT}" ENV CUDNN_ROOT "${CUDAToolkit_LIBRARY_DIR}"
  PATH_SUFFIXES lib lib64 lib/x64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN not found: set CUDNN_ROOT or CUDNN_INCLUDE_DIR and CUDNN_LIBRARY")
endif()

add_library(lab4 STATIC src/mlp.cu src/kernels.cu)
target_include_directories(
  lab4
  PUBLIC include
  PRIVATE "${CUDNN_INCLUDE_DIR}")
target_link_libraries(
  lab4
  PUBLIC CUDA::cudart
  PRIVATE CUDA::cublas "${CUDNN_LIBRARY}")
if(TARGET CUDA::nvtx3)
  target_link_libraries(lab4 PUBLIC CUDA::nvtx3)
  target_compile_definitions(lab4 PUBLIC LAB4_NVTX)
else()
  message(WARNING "NVTX3 not found; profiling ranges will be disabled")
endif()

add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE lab4)
add_executable(lab4_check tests/check.cu)
target_link_libraries(lab4_check PRIVATE lab4)
add_executable(lab4_bench tools/bench.cu)
target_link_libraries(lab4_bench PRIVATE lab4)
