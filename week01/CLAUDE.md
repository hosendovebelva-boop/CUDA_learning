# CLAUDE.md

## Project

This is a Week 1 CUDA learning project. The goal is to build a small but complete GPU development loop:

- CUDA project structure.
- `vector add` kernel and host wrapper.
- correctness test.
- CUDA event benchmark.
- clear Agent safety boundaries.

## Build

- Configure: `cmake -S . -B build`
- Build: `cmake --build build`
- Test: `./build/test_vector_add`
- Benchmark: `./build/bench_vector_add`

The Makefile is a convenience wrapper:

- Build: `make`
- Test: `make test`
- Benchmark: `make bench`
- Clean: `make clean`

## Code Style

- Use Modern C++ on the host side.
- Use RAII for CUDA resources.
- Keep kernels small and measurable.
- Keep correctness tests separate from benchmarks.
- Benchmark output must include correctness status.
- Add comments that explain CUDA concepts, not obvious C++ syntax.

## Safety

- Do not install CUDA Toolkit, change GPU drivers, or edit system PATH without user confirmation.
- Do not delete benchmark data without confirmation.
- Do not run destructive git commands.
- Do not skip correctness checks to make benchmark numbers look better.

