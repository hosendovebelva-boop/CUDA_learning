BUILD_DIR := build
CUDA_ARCH ?= 75

.PHONY: all configure build test test-copy test-naive test-tiled test-padded bench \
       profile-copy profile-naive profile-tiled profile-padded clean

all: build

configure:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

build: configure
	cmake --build $(BUILD_DIR)

test: build
	./$(BUILD_DIR)/test_transpose_copy
	./$(BUILD_DIR)/test_transpose_naive
	./$(BUILD_DIR)/test_transpose_tiled
	./$(BUILD_DIR)/test_transpose_padded

test-copy: build
	./$(BUILD_DIR)/test_transpose_copy

test-naive: build
	./$(BUILD_DIR)/test_transpose_naive

test-tiled: build
	./$(BUILD_DIR)/test_transpose_tiled

test-padded: build
	./$(BUILD_DIR)/test_transpose_padded

bench: build
	./$(BUILD_DIR)/bench_transpose

profile-copy: build
	ncu --set full ./$(BUILD_DIR)/test_transpose_copy

profile-naive: build
	ncu --set full ./$(BUILD_DIR)/test_transpose_naive

profile-tiled: build
	ncu --set full ./$(BUILD_DIR)/test_transpose_tiled

profile-padded: build
	ncu --set full ./$(BUILD_DIR)/test_transpose_padded

clean:
	rm -rf $(BUILD_DIR)
