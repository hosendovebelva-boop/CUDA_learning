#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "test_utils.cuh"
#include "transpose_copy.cuh"

#include <cstdio>

bool run_test(int width, int height) {
    auto input = generate_matrix(width, height);

    auto gpu_out = copy_matrix(input, width, height);

    char name[128];
    std::snprintf(name, sizeof(name), "copy %dx%d", width, height);
    return check_matrix(gpu_out.data(), input.data(), gpu_out.size(), name);
}

int main() {
    std::printf("=== Test copy kernel ===\n\n");

    bool all_pass = true;

    // 方阵
    all_pass &= run_test(32, 32);
    all_pass &= run_test(1024, 1024);

    // 非方阵
    all_pass &= run_test(2048, 3072);
    all_pass &= run_test(3072, 2048);

    // 非 tile 对齐
    all_pass &= run_test(1000, 1000);
    all_pass &= run_test(100, 200);
    all_pass &= run_test(33, 65);

    std::printf("\n%s\n", all_pass ? "All tests PASSED" : "Some tests FAILED");
    return all_pass ? 0 : 1;
}
