BUILD_DIR := build
CUDA_ARCH ?= 75
NCU ?= sudo /usr/local/cuda/bin/ncu
NCU_SET ?= full
PROFILE_M ?= 1024
PROFILE_N ?= 1024
PROFILE_K ?= 1024
PROFILE_WARMUP ?= 1
PROFILE_BENCH_ARGS = --profile --m $(PROFILE_M) --n $(PROFILE_N) --k $(PROFILE_K) --warmup $(PROFILE_WARMUP)

.PHONY: all configure build test test-naive test-tiled test-register test-cublas bench \
       profile-naive profile-tiled profile-register profile-cublas \
       profile-bench-naive profile-bench-tiled profile-bench-register profile-bench-cublas clean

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
	$(NCU) --set $(NCU_SET) ./$(BUILD_DIR)/test_matmul_naive

profile-tiled: build
	$(NCU) --set $(NCU_SET) ./$(BUILD_DIR)/test_matmul_tiled

profile-register: build
	$(NCU) --set $(NCU_SET) ./$(BUILD_DIR)/test_matmul_register

profile-cublas: build
	$(NCU) --set $(NCU_SET) ./$(BUILD_DIR)/test_matmul_cublas

profile-bench-naive: build
	$(NCU) --profile-from-start off --set $(NCU_SET) --target-processes all ./$(BUILD_DIR)/bench_matmul $(PROFILE_BENCH_ARGS) --kernel naive

profile-bench-tiled: build
	$(NCU) --profile-from-start off --set $(NCU_SET) --target-processes all ./$(BUILD_DIR)/bench_matmul $(PROFILE_BENCH_ARGS) --kernel tiled

profile-bench-register: build
	$(NCU) --profile-from-start off --set $(NCU_SET) --target-processes all ./$(BUILD_DIR)/bench_matmul $(PROFILE_BENCH_ARGS) --kernel register

profile-bench-cublas: build
	$(NCU) --profile-from-start off --set $(NCU_SET) --target-processes all ./$(BUILD_DIR)/bench_matmul $(PROFILE_BENCH_ARGS) --kernel cublas

clean:
	rm -rf $(BUILD_DIR)
