cmake_minimum_required(VERSION 3.18)

project(MatMul LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# cuBLAS baseline 需要 CUDA Toolkit 提供的 imported target CUDA::cublas
find_package(CUDAToolkit REQUIRED)

# 库目标（四个 matmul 实现）
add_library(matmul_lib
    src/matmul_naive.cu
    src/matmul_tiled.cu
    src/matmul_register.cu
    src/matmul_cublas.cu
)
target_include_directories(matmul_lib PUBLIC include src)
# cublas baseline 在库内部，PUBLIC 链接让 test/bench 也能拿到
target_link_libraries(matmul_lib PUBLIC CUDA::cublas)

# 测试目标（每个版本一个）
foreach(variant naive tiled register cublas)
    add_executable(test_matmul_${variant} tests/test_matmul_${variant}.cu)
    target_link_libraries(test_matmul_${variant} PRIVATE matmul_lib)
endforeach()

# Benchmark 目标
add_executable(bench_matmul benchmarks/bench_matmul.cu)
target_link_libraries(bench_matmul PRIVATE matmul_lib)
