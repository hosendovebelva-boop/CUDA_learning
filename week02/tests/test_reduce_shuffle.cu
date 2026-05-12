#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "reduce_shuffle.cuh"
#include "test_utils.cuh"

#include <cstdio>
#include <vector>

/*
 * Day3 正确性测试：reduce_shuffle
 *
 * 与 Day1/2 相同的测试用例，验证 warp shuffle reduce 的正确性。
 */

template <typename T>
bool run_test(int n, const char* type_name) {
    auto h_input = generate_input<T>(n);
    T cpu_sum = sum_reference<T>(h_input, n);

    DeviceBuffer<T> d_input(n);
    CUDA_CHECK(cudaMemcpy(d_input.get(), h_input.data(),
                          n * sizeof(T), cudaMemcpyHostToDevice));

    T gpu_sum = reduce_shuffle<T>(d_input.get(), n);

    char name[256];
    std::snprintf(name, sizeof(name), "shuffle<%s> n=%d", type_name, n);
    return check_result<T>(gpu_sum, cpu_sum, name);
}

int main() {
    std::printf("=== Test reduce_shuffle ===\n\n");

    bool all_pass = true;

    // float 测试
    std::printf("--- float ---\n");
    all_pass &= run_test<float>(1, "float");
    all_pass &= run_test<float>(1024, "float");
    all_pass &= run_test<float>(1 << 20, "float");
    all_pass &= run_test<float>(1000, "float");

    // int 测试
    std::printf("\n--- int ---\n");
    all_pass &= run_test<int>(1, "int");
    all_pass &= run_test<int>(1024, "int");
    all_pass &= run_test<int>(1 << 20, "int");
    all_pass &= run_test<int>(1000, "int");

    std::printf("\n%s\n", all_pass ? "All tests PASSED" : "Some tests FAILED");
    return all_pass ? 0 : 1;
}
