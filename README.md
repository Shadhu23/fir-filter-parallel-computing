# FIR Digital Filter Bank — Parallel Computing Implementations

A Finite Impulse Response (FIR) digital filter applied to a large signal, implemented across four parallel computing paradigms to benchmark performance and scalability.

---

## Overview

This project implements a **64-tap moving-average FIR filter** over a signal of 10 million samples. The same algorithm is implemented in four ways, from a serial baseline to GPU-accelerated CUDA, allowing direct performance comparison across frameworks.

| Implementation | Parallelism Model | Key Technique |
|---|---|---|
| Serial | None (baseline) | Reference implementation |
| OpenMP | Shared-memory threads | `#pragma omp parallel for schedule(static)` |
| MPI | Distributed-memory processes | `MPI_Bcast` + `MPI_Gatherv` |
| CUDA | GPU thread-level | One thread per output sample, `__constant__` memory |

---

## Algorithm

A discrete-time FIR filter computes each output sample as a weighted sum of past input samples:

```
y[n] = Σ h[k] · x[n-k],  k = 0 to FILTER_SIZE-1
```

All filter coefficients are set to `1/FILTER_SIZE`, making this a moving-average (low-pass) filter.

---

## Parameters

| Parameter | Value |
|---|---|
| `SIGNAL_SIZE` | 10,000,000 samples |
| `FILTER_SIZE` | 64 taps |
| Data type | `double` (64-bit float) |
| Filter coefficients | `1/64 ≈ 0.015625` (uniform) |

---

## Files

```
.
├── fir_serial.c        # Serial baseline
├── fir_openmp.c        # OpenMP shared-memory parallel
├── fir_mpi.c           # MPI distributed-memory parallel
├── fir_cuda.cu         # CUDA GPU parallel
└── README.md
```

---

## Build & Run

### Serial
```bash
gcc -O2 -o fir_serial fir_serial.c
./fir_serial
```

### OpenMP
```bash
gcc -O2 -fopenmp -o fir_openmp fir_openmp.c
OMP_NUM_THREADS=8 ./fir_openmp
```

### MPI
```bash
mpicc -O2 -o fir_mpi fir_mpi.c
mpirun -np 4 ./fir_mpi
```

### CUDA
```bash
nvcc -O2 -o fir_cuda fir_cuda.cu
./fir_cuda
```

> For CUDA on Google Colab (no local GPU):
> ```python
> %%writefile fir_cuda.cu
> # paste source here
> !nvcc -O2 -o fir_cuda fir_cuda.cu && ./fir_cuda
> ```

---

## Benchmark Results

All benchmarks run on a 10,000,000-sample signal with a 64-tap filter. Output correctness verified across all implementations: `Sample Output[100] = 66.9375`.

### OpenMP — Threads vs Execution Time

| Threads | Execution Time (s) | Speedup |
|---|---|---|
| 1 | 0.315000 | 1.00x |
| 2 | 0.192000 | 1.64x |
| 4 | 0.100000 | 3.15x |
| 8 | 0.092000 | 3.42x |

### MPI — Processes vs Execution Time

| Processes | Execution Time (s) | Speedup |
|---|---|---|
| 1 | 0.775060 | 1.00x |
| 2 | 0.652709 | 1.19x |
| 4 | 0.744076 | 1.04x |
| 8 | 0.718749 | 1.08x |

> Note: MPI uses `MPI_Bcast` to distribute the full input signal to all processes, so communication overhead at larger process counts offsets computation gains on a single machine. Performance would improve significantly on a true multi-node cluster.

### CUDA — GPU Execution

| Configuration | Execution Time (s) | Speedup vs OpenMP Serial |
|---|---|---|
| 256 threads/block | 0.002047 | ~154x |

> CUDA timing measured with CUDA Events, capturing kernel execution only (excludes host-device memory transfer).

### Comparative Summary

| Implementation | Best Time (s) | Best Speedup |
|---|---|---|
| OpenMP (8 threads) | 0.092000 | 3.42x |
| MPI (2 processes) | 0.652709 | 1.19x |
| CUDA (256 tpb) | 0.002047 | ~154x |

CUDA delivers by far the largest speedup due to massive thread-level parallelism. OpenMP scales well on shared memory up to the physical core count. MPI overhead dominates on a single machine but would scale better across multiple nodes.

---

## Implementation Notes

### OpenMP
The outer convolution loop is parallelized with a static schedule. Each thread operates on an independent output index, so no synchronization or reduction is needed. `sum` is declared inside the loop body making it implicitly private per thread.

### MPI
The full input signal is broadcast to all processes via `MPI_Bcast`. Each process computes its assigned output range independently. Results are collected with `MPI_Gatherv`, which handles uneven distributions when `SIGNAL_SIZE` is not perfectly divisible by the process count.

### CUDA
Each GPU thread computes one output sample. Filter coefficients are stored in `__constant__` memory for fast broadcast reads across all threads. Timing is measured with CUDA Events placed around the kernel launch, with `cudaEventSynchronize` ensuring the kernel completes before elapsed time is read.

---

## Requirements

| Framework | Requirement |
|---|---|
| OpenMP | GCC 4.2+ with `-fopenmp` |
| MPI | OpenMPI or MPICH |
| CUDA | CUDA Toolkit 11.0+, NVIDIA GPU |

---

## Key Concepts Demonstrated

- Parallel loop decomposition (OpenMP)
- Domain decomposition with collective communication (MPI Bcast/Gatherv)
- GPU memory hierarchy (`__constant__` memory, global memory coalescing)
- Performance benchmarking across serial and parallel frameworks
- Speedup and scalability analysis
