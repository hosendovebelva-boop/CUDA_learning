# CLAUDE.md

## Project

This is a Week 2 CUDA learning project. The goal is to learn parallel reduction (sum) through three progressively optimized implementations:

- Naive reduce (thread 0 loops within each block).
- Shared memory reduce (binary tree reduction in shared memory).
- Warp shuffle reduce (warp-level intrinsics + shared memory).

## Build

- Configure: `cmake -S . -B build`
- Build: `cmake --build build`
- Test all: `make test`
- Test individual: `make test-naive`, `make test-shared`, `make test-shuffle`
- Benchmark: `make bench`

The Makefile is a convenience wrapper:

- Build: `make`
- Test: `make test`
- Benchmark: `make bench`
- Clean: `make clean`

## Code Style

- Use Modern C++ on the host side.
- Use RAII for CUDA resources (DeviceBuffer).
- Keep kernels small and measurable.
- Keep correctness tests separate from benchmarks.
- Benchmark output must include correctness status.
- Add comments that explain CUDA concepts, not obvious C++ syntax.
- All reduce functions share the same template API signature.

## Safety

- Do not install CUDA Toolkit, change GPU drivers, or edit system PATH without user confirmation.
- Do not delete benchmark data without confirmation.
- Do not run destructive git commands.
- Do not skip correctness checks to make benchmark numbers look better.
