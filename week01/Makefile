BUILD_DIR := build
CUDA_ARCH ?= 75

.PHONY: all configure build test bench clean

all: build

configure:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

build: configure
	cmake --build $(BUILD_DIR)

test: build
	./$(BUILD_DIR)/test_vector_add

bench: build
	./$(BUILD_DIR)/bench_vector_add

clean:
	rm -rf $(BUILD_DIR)
