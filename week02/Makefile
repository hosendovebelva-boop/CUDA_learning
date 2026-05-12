BUILD_DIR := build
CUDA_ARCH ?= 75

.PHONY: all configure build test test-naive test-shared test-shuffle bench clean

all: build

configure:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

build: configure
	cmake --build $(BUILD_DIR)

test: build
	./$(BUILD_DIR)/test_reduce_naive
	./$(BUILD_DIR)/test_reduce_shared
	./$(BUILD_DIR)/test_reduce_shuffle

test-naive: build
	./$(BUILD_DIR)/test_reduce_naive

test-shared: build
	./$(BUILD_DIR)/test_reduce_shared

test-shuffle: build
	./$(BUILD_DIR)/test_reduce_shuffle

bench: build
	./$(BUILD_DIR)/bench_reduce

clean:
	rm -rf $(BUILD_DIR)
