#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

/*
 * test_utils.cuh
 *
 * 测试工具集：
 *   generate_input<T>(n) — 生成测试输入
 *   sum_reference<T>(data, n) — CPU 参考求和
 *   check_result<T>(gpu, cpu, name) — 比较并打印 PASS/FAIL
 *
 * float 用 double 累加避免精度丢失。
 * int 必须精确匹配。
 */

// --- 输入生成 ---

template <typename T>
std::vector<T> generate_input(int n) {
    std::vector<T> data(n);
    std::mt19937 rng(42);  // 固定种子，结果可复现

    if constexpr (std::is_floating_point_v<T>) {
        std::uniform_real_distribution<T> dist(0.0, 1.0);
        for (int i = 0; i < n; ++i) {
            data[i] = dist(rng);
        }
    } else {
        std::uniform_int_distribution<T> dist(0, 99);
        for (int i = 0; i < n; ++i) {
            data[i] = dist(rng);
        }
    }

    return data;
}

// --- CPU 参考求和 ---

// float/double: 用 double 累加，避免大规模求和时精度丢失
template <typename T>
T sum_reference(const std::vector<T>& data, int n) {
    if constexpr (std::is_floating_point_v<T>) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc += static_cast<double>(data[i]);
        }
        return static_cast<T>(acc);
    } else {
        T acc = 0;
        for (int i = 0; i < n; ++i) {
            acc += data[i];
        }
        return acc;
    }
}

// --- 结果验证 ---

template <typename T>
bool check_result(T gpu_result, T cpu_result, const std::string& name) {
    bool pass = false;

    if constexpr (std::is_floating_point_v<T>) {
        // float 允许 1e-3 相对误差（大规模求和有累积误差）
        T denom = std::abs(cpu_result) > static_cast<T>(1e-6) ? std::abs(cpu_result) : static_cast<T>(1e-6);
        T rel_err = std::abs(gpu_result - cpu_result) / denom;
        pass = rel_err < static_cast<T>(1e-3);

        if (pass) {
            std::printf("[PASS] %s  gpu=%.6f  cpu=%.6f  rel_err=%.2e\n",
                        name.c_str(),
                        static_cast<double>(gpu_result),
                        static_cast<double>(cpu_result),
                        static_cast<double>(rel_err));
        } else {
            std::printf("[FAIL] %s  gpu=%.6f  cpu=%.6f  rel_err=%.2e\n",
                        name.c_str(),
                        static_cast<double>(gpu_result),
                        static_cast<double>(cpu_result),
                        static_cast<double>(rel_err));
        }
    } else {
        // int 必须精确匹配
        pass = (gpu_result == cpu_result);

        if (pass) {
            std::printf("[PASS] %s  gpu=%d  cpu=%d\n",
                        name.c_str(),
                        static_cast<int>(gpu_result),
                        static_cast<int>(cpu_result));
        } else {
            std::printf("[FAIL] %s  gpu=%d  cpu=%d\n",
                        name.c_str(),
                        static_cast<int>(gpu_result),
                        static_cast<int>(cpu_result));
        }
    }

    return pass;
}
