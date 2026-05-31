#include "cuda_check.cuh"
#include "test_utils.cuh"
#include "matmul_tiled.cuh"

#include <cstdio>
#include <vector>

bool run_test(int M, int N, int K) {
    auto A = generate_matrix(M, K);
    auto B = generate_matrix(K, N);

    std::vector<float> cpu_out(static_cast<std::size_t>(M) * N);
    cpu_matmul(A.data(), B.data(), cpu_out.data(), M, N, K);

    auto gpu_out = matmul_tiled(A, B, M, N, K);

    char name[128];
    std::snprintf(name, sizeof(name), "tiled M=%d N=%d K=%d", M, N, K);
    return check_matrix(gpu_out.data(), cpu_out.data(), gpu_out.size(), name);
}

int main() {
    std::printf("=== Test tiled matmul ===\n\n");

    bool all_pass = true;

    // debug / 小方阵
    all_pass &= run_test(16, 16, 16);
    all_pass &= run_test(128, 128, 128);
    all_pass &= run_test(256, 256, 256);

    // 非方阵
    all_pass &= run_test(128, 256, 64);
    all_pass &= run_test(200, 100, 300);

    // 非对齐（不是 TILE=16 的整数倍，检验越界补 0）
    all_pass &= run_test(130, 70, 90);
    all_pass &= run_test(17, 33, 65);

    std::printf("\n%s\n", all_pass ? "All tests PASSED" : "Some tests FAILED");
    return all_pass ? 0 : 1;
}
