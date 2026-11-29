cmake_minimum_required(VERSION 3.20)
project(lab2 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# Кластер: Quadro RTX 6000 (compute capability 7.5). PTX compute_75 JIT-компилируется и на более
# новых GPU (локально RTX 3070, 8.6). Переопределить: -DLAB2_CUDA_ARCH=86.
set(LAB2_CUDA_ARCH
    75
    CACHE STRING "CUDA architecture for lab targets")

# Программа для сдачи: режимы naive и tiled.
add_executable(submission src/main.cu src/kernels.cu)

# Замеры: naive, tiled, cuBLAS и эксперимент с bank conflicts. CI собирает только submission.
add_executable(bench src/bench.cu src/kernels.cu)
target_link_libraries(bench PRIVATE CUDA::cublas)

foreach(target submission bench)
  target_include_directories(${target} PRIVATE include)
  set_target_properties(
    ${target}
    PROPERTIES CXX_STANDARD 17
               CUDA_STANDARD 17
               CXX_STANDARD_REQUIRED ON
               CUDA_STANDARD_REQUIRED ON
               CUDA_ARCHITECTURES ${LAB2_CUDA_ARCH})
  target_compile_options(${target} PRIVATE $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>)
endforeach()
