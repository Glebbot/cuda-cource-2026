cmake_minimum_required(VERSION 3.24)
project(lab5 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)
find_path(
  CUDNN_INCLUDE_DIR
  NAMES cudnn.h
  HINTS ${CUDNN_ROOT} ENV CUDNN_ROOT ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include include/x86_64-linux-gnu REQUIRED)
find_library(
  CUDNN_LIBRARY
  NAMES cudnn
  HINTS ${CUDNN_ROOT} ENV CUDNN_ROOT ${CUDAToolkit_LIBRARY_DIR}
  PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu REQUIRED)

option(LAB5_NVTX "Annotate training steps for Nsight Systems" OFF)
option(LAB5_CUDNN_BIAS_BACKWARD "Use cuDNN bias gradients for baseline measurements" OFF)

add_library(lab5_ops STATIC src/loss_norm.cu src/scan.cu)
target_include_directories(lab5_ops PUBLIC include)
target_link_libraries(lab5_ops PUBLIC CUDA::cudart)

add_library(lab5_model STATIC src/model.cu)
target_include_directories(lab5_model PRIVATE ${CUDNN_INCLUDE_DIR})
target_link_libraries(
  lab5_model
  PUBLIC lab5_ops
  PRIVATE CUDA::cublas ${CUDNN_LIBRARY})
if(LAB5_CUDNN_BIAS_BACKWARD)
  target_compile_definitions(lab5_model PRIVATE LAB5_CUDNN_BIAS_BACKWARD)
endif()

add_executable(submission src/cli.cpp src/io.cpp src/main.cu)
target_link_libraries(submission PRIVATE lab5_model)

if(LAB5_NVTX)
  find_path(
    NVTX_INCLUDE_DIR
    NAMES nvtx3/nvToolsExt.h
    HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
  foreach(target lab5_model submission)
    target_include_directories(${target} PRIVATE ${NVTX_INCLUDE_DIR})
    target_compile_definitions(${target} PRIVATE LAB5_NVTX)
    target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
  endforeach()
endif()

add_executable(lab5_ops_check tests/ops_check.cu)
target_link_libraries(lab5_ops_check PRIVATE lab5_ops)
add_executable(lab5_model_check tests/model_check.cu)
target_link_libraries(lab5_model_check PRIVATE lab5_model)

enable_testing()
add_test(NAME lab5_ops_check COMMAND lab5_ops_check)
add_test(NAME lab5_model_check COMMAND lab5_model_check)
