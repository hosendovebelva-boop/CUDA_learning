#include "matmul_cublas.cuh"
#include "cuda_check.cuh"
#include "device_buffer.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

/*
 * cuBLAS 错误检查（和 CUDA_CHECK 同风格）。
 */
static void check_cublas(cublasStatus_t status, const char* expr, const char* file, int line) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return;
    }
    throw std::runtime_error(
        std::string("cuBLAS error: status=") + std::to_string(static_cast<int>(status)) +
        "\n  expression: " + expr +
        "\n  location: " + file + ":" + std::to_string(line));
}
#define CUBLAS_CHECK(expr) check_cublas((expr), #expr, __FILE__, __LINE__)

/*
 * 复用同一个 cuBLAS handle：创建/销毁 handle 有固定开销，
 * 如果每次 launch 都重建会污染 benchmark 计时，所以用函数内 static 单例。
 */
static cublasHandle_t get_handle() {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        CUBLAS_CHECK(cublasCreate(&handle));
    }
    return handle;
}

/*
 * row-major C = A·B 的 cuBLAS 实现（不做显式转置）。
 *
 * 推导：
 *   我们要的 C 是 row-major M×N。row-major M×N 在内存里和 column-major N×M 完全一致，
 *   也就是说：「row-major C」== 「column-major Cᵀ」。
 *   而 Cᵀ = (A·B)ᵀ = Bᵀ·Aᵀ。
 *
 *   把 row-major 的 B(K×N) 直接当成 column-major，它就是 Bᵀ(N×K)，leading dim = N；
 *   把 row-major 的 A(M×K) 直接当成 column-major，它就是 Aᵀ(K×M)，leading dim = K。
 *   于是 column-major 下的乘法  (N×K)·(K×M) = (N×M)  正好就是 Cᵀ，
 *   写回 dC（leading dim = N）后，按 row-major 读出来就是 M×N 的 C。
 *
 * 对应到 cublasSgemm(handle, opA, opB, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)：
 *   opA = opB = N（不转置）
 *   m = N, n = M, k = K
 *   A 参数 = dB, lda = N
 *   B 参数 = dA, ldb = K
 *   C 参数 = dC, ldc = N
 */
void launch_matmul_cublas(const float* dA, const float* dB, float* dC, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasHandle_t handle = get_handle();

    CUBLAS_CHECK(cublasSgemm(handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             dB, N,
                             dA, K,
                             &beta,
                             dC, N));
}

std::vector<float> matmul_cublas(const std::vector<float>& A, const std::vector<float>& B,
                                 int M, int N, int K) {
    DeviceBuffer<float> dA(static_cast<std::size_t>(M) * K);
    DeviceBuffer<float> dB(static_cast<std::size_t>(K) * N);
    DeviceBuffer<float> dC(static_cast<std::size_t>(M) * N);

    CUDA_CHECK(cudaMemcpy(dA.get(), A.data(), dA.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.get(), B.data(), dB.bytes(), cudaMemcpyHostToDevice));

    launch_matmul_cublas(dA.get(), dB.get(), dC.get(), M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> result(static_cast<std::size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(result.data(), dC.get(), dC.bytes(), cudaMemcpyDeviceToHost));
    return result;
}
