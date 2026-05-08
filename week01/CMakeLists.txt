cmake_minimum_required(VERSION 3.18)

project(cuda01 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 这个项目第一天先不强制指定具体 GPU 架构。
# 如果你的 CMake 版本或 CUDA Toolkit 需要显式架构，可以配置时传入：
#   cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86

add_library(vector_add_lib
    src/vector_add.cu
)

target_include_directories(vector_add_lib
    PUBLIC
        include
        src
)

add_executable(test_vector_add
    tests/test_vector_add.cu
)

target_link_libraries(test_vector_add
    PRIVATE
        vector_add_lib
)

add_executable(bench_vector_add
    benchmarks/bench_vector_add.cu
)

target_link_libraries(bench_vector_add
    PRIVATE
        vector_add_lib
)
