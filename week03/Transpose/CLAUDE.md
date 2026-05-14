# CLAUDE.md

## Project

This is a Week 3 CUDA learning project. The goal is to learn memory coalescing, shared memory tiling, and bank conflict through matrix transpose:

- Copy kernel (bandwidth baseline).
- Naive transpose (uncoalesced write).
- Shared memory tiled transpose (coalesced read + write, has bank conflict).
- Padded tiled transpose (eliminates bank conflict with +1 padding).

## Build

- Configure: `cmake -S . -B build`
- Build: `cmake --build build`
- Test all: `make test`
- Test individual: `make test-copy`, `make test-naive`, `make test-tiled`, `make test-padded`
- Benchmark: `make bench`
- Profile: `make profile-copy`, `make profile-naive`, `make profile-tiled`, `make profile-padded`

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
- Add comments that explain CUDA concepts (memory coalescing, bank conflict), not obvious C++ syntax.
- All transpose functions share the same API signature: launch_*(d_in, d_out, width, height).

## Safety

- Do not install CUDA Toolkit, change GPU drivers, or edit system PATH without user confirmation.
- Do not delete benchmark data without confirmation.
- Do not run destructive git commands.
- Do not skip correctness checks to make benchmark numbers look better.
