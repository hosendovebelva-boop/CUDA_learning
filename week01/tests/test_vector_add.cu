#include "vector_add.cuh"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect_close(float actual, float expected, int index) {
    constexpr float tolerance = 1e-5f;
    const float diff = std::fabs(actual - expected);
    if (diff <= tolerance) {
        return;
    }

    throw std::runtime_error(
        "Mismatch at index " + std::to_string(index) +
        ": actual=" + std::to_string(actual) +
        ", expected=" + std::to_string(expected) +
        ", diff=" + std::to_string(diff));
}

void run_case(const std::vector<float>& a, const std::vector<float>& b) {
    const std::vector<float> c = vector_add(a, b);

    if (c.size() != a.size()) {
        throw std::runtime_error("output size does not match input size");
    }

    for (std::size_t i = 0; i < c.size(); ++i) {
        expect_close(c[i], a[i] + b[i], static_cast<int>(i));
    }
}

}  // namespace

int main() {
    try {
        /*
         * 小规模测试：
         * 直接对应 Week 1 的验收标准：
         *   [1, 2, 3] + [4, 5, 6] = [5, 7, 9]
         */
        run_case({1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f});

        /*
         * 非 block 对齐长度测试：
         * 1000 不能被 256 整除，用来验证 kernel 里的 idx < n 边界保护。
         */
        std::vector<float> a(1000);
        std::vector<float> b(1000);
        for (int i = 0; i < 1000; ++i) {
            a[i] = static_cast<float>(i) * 0.5f;
            b[i] = static_cast<float>(i) * 0.25f;
        }
        run_case(a, b);

        /*
         * 大规模测试：
         * 验证项目不仅能跑通 toy input，也能覆盖更接近真实 GPU 并行规模的数据量。
         */
        a.resize(1 << 20);
        b.resize(1 << 20);
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] = static_cast<float>(i % 97) * 0.1f;
            b[i] = static_cast<float>(i % 53) * 0.2f;
        }
        run_case(a, b);

        std::cout << "test_vector_add: PASS\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "test_vector_add: FAIL\n" << error.what() << "\n";
        return EXIT_FAILURE;
    }
}
