#include "cuda_check.cuh"
#include "test_utils.cuh"
#include "matmul_cublas.cuh"

#include <cstdio>
#include <vector>

/*
 * cuBLAS 测试的重点是确认 row-major / column-major 映射没搞反：
 * 如果 cublasSgemm 的参数顺序写错，结果会是转置过的 Cᵀ，
 * 在非方阵（M != N）上立刻暴露为 [FAIL]。所以这里特意包含非方阵 shape。
 */
bool run_test(int M, int N, int K) {
    auto A = generate_matrix(M, K);
    auto B = generate_matrix(K, N);

    std::vector<float> cpu_out(static_cast<std::size_t>(M) * N);
    cpu_matmul(A.data(), B.data(), cpu_out.data(), M, N, K);

    auto gpu_out = matmul_cublas(A, B, M, N, K);

    char name[128];
    std::snprintf(name, sizeof(name), "cublas M=%d N=%d K=%d", M, N, K);
    return check_matrix(gpu_out.data(), cpu_out.data(), gpu_out.size(), name);
}

int main() {
    std::printf("=== Test cuBLAS matmul ===\n\n");

    bool all_pass = true;

    all_pass &= run_test(16, 16, 16);
    all_pass &= run_test(128, 128, 128);

    // 非方阵：catch 转置 bug 的关键用例
    all_pass &= run_test(128, 256, 64);
    all_pass &= run_test(200, 100, 300);

    // 非对齐
    all_pass &= run_test(130, 70, 90);
    all_pass &= run_test(17, 33, 65);

    std::printf("\n%s\n", all_pass ? "All tests PASSED" : "Some tests FAILED");
    return all_pass ? 0 : 1;
}
