#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

/*
 * cuda_check.cuh
 *
 * CUDA Runtime API 是 C 风格接口，常见函数会返回 cudaError_t：
 *
 *   cudaMalloc(...)
 *   cudaMemcpy(...)
 *   cudaEventCreate(...)
 *   cudaFree(...)
 *
 * 如果不检查返回值，程序可能在很久之后才暴露错误，定位成本很高。
 * 第一周建议每一次 CUDA Runtime API 调用都经过 CUDA_CHECK。
 */

inline void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status == cudaSuccess) {
        return;
    }

    throw std::runtime_error(
        std::string("CUDA error: ") + cudaGetErrorString(status) +
        "\n  expression: " + expression +
        "\n  location: " + file + ":" + std::to_string(line));
}

#define CUDA_CHECK(expr) check_cuda((expr), #expr, __FILE__, __LINE__)

