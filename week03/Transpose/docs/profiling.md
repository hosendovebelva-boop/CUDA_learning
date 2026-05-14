# Profiling Report — Matrix Transpose

## Environment

```
GPU:
CUDA Toolkit:
Driver:
OS:
```

## Results

### 1024 x 1024

```
Kernel       Avg(ms)    Min(ms)    Max(ms)    BW(GB/s)   Check
copy
naive
tiled
padded
```

### 4096 x 4096

```
Kernel       Avg(ms)    Min(ms)    Max(ms)    BW(GB/s)   Check
copy
naive
tiled
padded
```

### 2048 x 3072 (non-square)

```
Kernel       Avg(ms)    Min(ms)    Max(ms)    BW(GB/s)   Check
copy
naive
tiled
padded
```

### 1000 x 1000 (non-tile-aligned)

```
Kernel       Avg(ms)    Min(ms)    Max(ms)    BW(GB/s)   Check
copy
naive
tiled
padded
```

## Nsight Compute Observations

### Global Memory

- copy baseline throughput:
- naive transpose load throughput:
- naive transpose store throughput:
- tiled transpose load throughput:
- tiled transpose store throughput:

### Shared Memory

- tiled: bank conflict count:
- padded: bank conflict count:

### Occupancy

- copy:
- naive:
- tiled:
- padded:

## Analysis

### Observation


### Bottleneck


### Evidence


### Conclusion

