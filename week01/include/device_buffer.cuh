#pragma once

#include "cuda_check.cuh"

#include <cstddef>

/*
 * DeviceBuffer
 *
 * 这个类是一个最小 RAII 封装：
 *
 *   构造函数：cudaMalloc 申请 GPU 显存。
 *   析构函数：cudaFree 释放 GPU 显存。
 *
 * RAII 的价值：
 *   1. 正常返回时会自动释放资源。
 *   2. 中途抛异常时也会自动释放资源。
 *   3. host 侧 vector 和 device 侧 memory 的生命周期都更清楚。
 *
 * 注意：
 *   DeviceBuffer 禁止拷贝，因为两个对象不能同时“拥有”同一块显存。
 *   否则析构时会发生 double free。
 */

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count_ > 0) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), count_ * sizeof(T)));
        }
    }

    ~DeviceBuffer() {
        // 析构函数里不抛异常。cudaFree 失败时这里无法安全恢复，所以只做释放尝试。
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this == &other) {
            return *this;
        }

        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }

        ptr_ = other.ptr_;
        count_ = other.count_;
        other.ptr_ = nullptr;
        other.count_ = 0;
        return *this;
    }

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    std::size_t size() const { return count_; }
    std::size_t bytes() const { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

