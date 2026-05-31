BUILD_DIR := build
CUDA_ARCH ?= 75

.PHONY: all configure build test test-naive test-tiled test-register test-cublas bench \
       profile-naive profile-tiled profile-register profile-cublas clean

all: build

configure:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

build: configure
	cmake --build $(BUILD_DIR)

test: build
	./$(BUILD_DIR)/test_matmul_naive
	./$(BUILD_DIR)/test_matmul_tiled
	./$(BUILD_DIR)/test_matmul_register
	./$(BUILD_DIR)/test_matmul_cublas

test-naive: build
	./$(BUILD_DIR)/test_matmul_naive

test-tiled: build
	./$(BUILD_DIR)/test_matmul_tiled

test-register: build
	./$(BUILD_DIR)/test_matmul_register

test-cublas: build
	./$(BUILD_DIR)/test_matmul_cublas

bench: build
	./$(BUILD_DIR)/bench_matmul

profile-naive: build
	ncu --set full ./$(BUILD_DIR)/test_matmul_naive

profile-tiled: build
	ncu --set full ./$(BUILD_DIR)/test_matmul_tiled

profile-register: build
	ncu --set full ./$(BUILD_DIR)/test_matmul_register

profile-cublas: build
	ncu --set full ./$(BUILD_DIR)/test_matmul_cublas

clean:
	rm -rf $(BUILD_DIR)
