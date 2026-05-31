#include "cuda_check.cuh"
#include "device_buffer.cuh"
#include "test_utils.cuh"
#include "matmul_naive.cuh"
#include "matmul_tiled.cuh"
#include "matmul_register.cuh"
#include "matmul_cublas.cuh"

#include <cuda_profiler_api.h>
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * bench_matmul
 *
 * 对四个版本做统一 benchmark，主指标是 TFLOPS：
 *   FLOPs  = 2 * M * N * K
 *   TFLOPS = FLOPs / time_seconds / 1e12
 *
 * 正确性：先用 cuBLAS 在 device 上算一份参考 C（GPU↔GPU 精度一致），
 * 再把每个 kernel 的输出和它比，避免在 4096³ 上跑 CPU 三重循环（太慢）。
 */

using LaunchFunc = std::function<void(const float*, const float*, float*, int, int, int)>;

struct BenchResult {
    float avg_ms;
    float min_ms;
    float max_ms;
};

BenchResult bench_kernel(LaunchFunc launch, const float* dA, const float* dB, float* dC,
                         int M, int N, int K, int warmup, int repeat) {
    for (int i = 0; i < warmup; ++i) {
        launch(dA, dB, dC, M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> timings(repeat);
    for (int i = 0; i < repeat; ++i) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        launch(dA, dB, dC, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        timings[i] = ms;

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    float sum = 0.0f, mn = timings[0], mx = timings[0];
    for (float t : timings) {
        sum += t;
        mn = std::min(mn, t);
        mx = std::max(mx, t);
    }
    return {sum / repeat, mn, mx};
}

static float tflops_of(int M, int N, int K, float ms) {
    double flops = 2.0 * M * N * K;
    double seconds = static_cast<double>(ms) * 1e-3;
    return static_cast<float>(flops / seconds / 1e12);
}

static void print_usage(const char* prog) {
    std::printf(
        "Usage:\n"
        "  %s\n"
        "  %s --profile --kernel {naive|tiled|register|cublas} "
        "[--m M --n N --k K --warmup W]\n",
        prog, prog);
}

static int parse_int_arg(const char* value, const char* name, int min_value) {
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (value[0] == '\0' || *end != '\0' || parsed < min_value || parsed > 1'000'000) {
        throw std::runtime_error(std::string("invalid ") + name + ": " + value);
    }
    return static_cast<int>(parsed);
}

static LaunchFunc launch_for_kernel(const std::string& kernel) {
    if (kernel == "naive") {
        return launch_matmul_naive;
    }
    if (kernel == "tiled") {
        return launch_matmul_tiled;
    }
    if (kernel == "register") {
        return launch_matmul_register;
    }
    if (kernel == "cublas") {
        return launch_matmul_cublas;
    }
    throw std::runtime_error("unknown kernel: " + kernel);
}

void run_profile_kernel(const std::string& kernel, int M, int N, int K, int warmup) {
    std::size_t na = static_cast<std::size_t>(M) * K;
    std::size_t nb = static_cast<std::size_t>(K) * N;
    std::size_t nc = static_cast<std::size_t>(M) * N;

    std::printf("Profile mode: kernel=%s M=%d N=%d K=%d warmup=%d\n",
                kernel.c_str(), M, N, K, warmup);

    auto hA = generate_matrix(M, K);
    auto hB = generate_matrix(K, N);
    DeviceBuffer<float> dA(na), dB(nb), dC(nc);
    CUDA_CHECK(cudaMemcpy(dA.get(), hA.data(), na * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.get(), hB.data(), nb * sizeof(float), cudaMemcpyHostToDevice));

    auto launch = launch_for_kernel(kernel);
    for (int i = 0; i < warmup; ++i) {
        launch(dA.get(), dB.get(), dC.get(), M, N, K);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemset(dC.get(), 0, nc * sizeof(float)));
    CUDA_CHECK(cudaProfilerStart());
    launch(dA.get(), dB.get(), dC.get(), M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaProfilerStop());

    std::printf("Profile launch completed.\n");
}

void run_benchmark(int M, int N, int K, int warmup, int repeat, bool run_naive) {
    std::size_t na = static_cast<std::size_t>(M) * K;
    std::size_t nb = static_cast<std::size_t>(K) * N;
    std::size_t nc = static_cast<std::size_t>(M) * N;

    std::printf("--- M=%d N=%d K=%d  (FLOPs=%.3e) ---\n", M, N, K, 2.0 * M * N * K);

    auto hA = generate_matrix(M, K);
    auto hB = generate_matrix(K, N);

    DeviceBuffer<float> dA(na), dB(nb), dC(nc);
    CUDA_CHECK(cudaMemcpy(dA.get(), hA.data(), na * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB.get(), hB.data(), nb * sizeof(float), cudaMemcpyHostToDevice));

    // 参考结果：用 cuBLAS 算一份，拷回 host 作为 ground truth
    launch_matmul_cublas(dA.get(), dB.get(), dC.get(), M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> ref(nc);
    CUDA_CHECK(cudaMemcpy(ref.data(), dC.get(), nc * sizeof(float), cudaMemcpyDeviceToHost));

    struct KernelInfo {
        const char* name;
        LaunchFunc launch;
        bool enabled;
    };
    KernelInfo kernels[] = {
        {"naive",    launch_matmul_naive,    run_naive},
        {"tiled",    launch_matmul_tiled,    true},
        {"register", launch_matmul_register, true},
        {"cublas",   launch_matmul_cublas,   true},
    };

    std::printf("%-10s %10s %10s %10s %10s %7s\n",
                "Kernel", "Avg(ms)", "Min(ms)", "Max(ms)", "TFLOPS", "Check");

    for (auto& k : kernels) {
        if (!k.enabled) {
            std::printf("%-10s %10s %10s %10s %10s %7s\n",
                        k.name, "-", "-", "-", "-", "skip");
            continue;
        }

        CUDA_CHECK(cudaMemset(dC.get(), 0, nc * sizeof(float)));
        auto r = bench_kernel(k.launch, dA.get(), dB.get(), dC.get(), M, N, K, warmup, repeat);

        std::vector<float> h_out(nc);
        CUDA_CHECK(cudaMemcpy(h_out.data(), dC.get(), nc * sizeof(float), cudaMemcpyDeviceToHost));

        bool correct = true;
        for (std::size_t i = 0; i < nc; ++i) {
            float diff = std::fabs(h_out[i] - ref[i]);
            float denom = std::fabs(ref[i]) + 1e-4f;
            if (diff / denom > 2e-2f) { correct = false; break; }
        }

        std::printf("%-10s %10.4f %10.4f %10.4f %10.2f %7s\n",
                    k.name, r.avg_ms, r.min_ms, r.max_ms,
                    tflops_of(M, N, K, r.avg_ms), correct ? "OK" : "FAIL");
    }
    std::printf("\n");
}

int main(int argc, char** argv) {
    bool profile_mode = false;
    std::string kernel;
    int profile_m = 1024;
    int profile_n = 1024;
    int profile_k = 1024;
    int profile_warmup = 1;

    try {
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
                print_usage(argv[0]);
                return 0;
            } else if (std::strcmp(argv[i], "--profile") == 0) {
                profile_mode = true;
            } else if (std::strcmp(argv[i], "--kernel") == 0 && i + 1 < argc) {
                kernel = argv[++i];
            } else if (std::strcmp(argv[i], "--m") == 0 && i + 1 < argc) {
                profile_m = parse_int_arg(argv[++i], "--m", 1);
            } else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
                profile_n = parse_int_arg(argv[++i], "--n", 1);
            } else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
                profile_k = parse_int_arg(argv[++i], "--k", 1);
            } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
                profile_warmup = parse_int_arg(argv[++i], "--warmup", 0);
            } else {
                std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
                print_usage(argv[0]);
                return 2;
            }
        }

        if (profile_mode) {
            if (kernel.empty()) {
                std::fprintf(stderr, "--profile requires --kernel\n");
                print_usage(argv[0]);
                return 2;
            }
            run_profile_kernel(kernel, profile_m, profile_n, profile_k, profile_warmup);
            return 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        print_usage(argv[0]);
        return 2;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // sm_75 (Turing) 每个 SM 有 64 个 FP32 CUDA core
    const int fp32_cores_per_sm = 64;
    // CUDA 13 起 cudaDeviceProp::clockRate 被移除，改用 attribute 查询（单位 kHz）。
    int clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    double clock_ghz = clock_khz * 1e-6;
    double peak_tflops = 2.0 * prop.multiProcessorCount * fp32_cores_per_sm * clock_ghz / 1e3;

    std::printf("GPU: %s\n", prop.name);
    std::printf("SMs: %d, FP32 cores: %d, boost clock: %.3f GHz\n",
                prop.multiProcessorCount, prop.multiProcessorCount * fp32_cores_per_sm, clock_ghz);
    std::printf("Theoretical FP32 peak: %.2f TFLOPS\n", peak_tflops);
    std::printf("Shared memory per block: %zu bytes\n\n", prop.sharedMemPerBlock);

    // shape 矩阵（对应学习计划 Day 1 的表）。大 shape 用更少的 repeat 控制总时长。
    run_benchmark(128,  128,  128,  10, 50, true);
    run_benchmark(256,  256,  256,  10, 50, true);
    run_benchmark(1024, 1024, 1024, 5,  20, true);
    run_benchmark(1024, 4096, 4096, 3,  10, true);   // LLM-like
    run_benchmark(4096, 4096, 4096, 2,  5,  false);  // 大规模：naive 太慢，跳过

    return 0;
}
