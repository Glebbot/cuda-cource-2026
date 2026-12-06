cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_ARCHITECTURES
    75
    CACHE STRING "CUDA architectures")
project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(LODEPNG_DIR "${CMAKE_CURRENT_BINARY_DIR}/lodepng")
configure_file(third_party/lodepng/lodepng.header "${LODEPNG_DIR}/lodepng.h" COPYONLY)
configure_file(third_party/lodepng/lodepng.source "${LODEPNG_DIR}/lodepng.cpp" COPYONLY)
add_library(lodepng STATIC "${LODEPNG_DIR}/lodepng.cpp")
target_include_directories(lodepng SYSTEM PUBLIC "${LODEPNG_DIR}")

option(LAB3_BASELINE_TILE "Use the original linear shared tile loader" OFF)
add_library(sobel STATIC src/kernels.cu)
if(LAB3_BASELINE_TILE)
  target_compile_definitions(sobel PRIVATE LAB3_BASELINE_TILE)
endif()
target_include_directories(sobel PUBLIC include)
target_link_libraries(sobel PUBLIC CUDA::cudart)
target_compile_options(sobel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(submission src/main.cu src/image.cpp)
target_link_libraries(submission PRIVATE sobel lodepng)

add_executable(bench src/bench.cu)
target_link_libraries(bench PRIVATE sobel)
