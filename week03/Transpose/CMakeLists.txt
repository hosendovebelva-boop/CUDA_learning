cmake_minimum_required(VERSION 3.18)

project(Transpose LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 库目标（四个 transpose 实现）
add_library(transpose_lib
    src/transpose_copy.cu
    src/transpose_naive.cu
    src/transpose_tiled.cu
    src/transpose_padded.cu
)
target_include_directories(transpose_lib PUBLIC include src)

# 测试目标（每个版本一个）
foreach(variant copy naive tiled padded)
    add_executable(test_transpose_${variant} tests/test_transpose_${variant}.cu)
    target_link_libraries(test_transpose_${variant} PRIVATE transpose_lib)
endforeach()

# Benchmark 目标
add_executable(bench_transpose benchmarks/bench_transpose.cu)
target_link_libraries(bench_transpose PRIVATE transpose_lib)
