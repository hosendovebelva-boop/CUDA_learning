cmake_minimum_required(VERSION 3.18)

project(ParallelReduce LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 库目标（三个 reduce 实现）
add_library(reduce_lib
    src/reduce_naive.cu
    src/reduce_shared.cu
    src/reduce_shuffle.cu
)
target_include_directories(reduce_lib PUBLIC include src)

# 测试目标（每天一个）
foreach(day naive shared shuffle)
    add_executable(test_reduce_${day} tests/test_reduce_${day}.cu)
    target_link_libraries(test_reduce_${day} PRIVATE reduce_lib)
endforeach()

# Benchmark 目标
add_executable(bench_reduce benchmarks/bench_reduce.cu)
target_link_libraries(bench_reduce PRIVATE reduce_lib)
