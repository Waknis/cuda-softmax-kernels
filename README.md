# CUDA Softmax Kernels

[![CI](https://github.com/Waknis/cuda-softmax-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/Waknis/cuda-softmax-kernels/actions/workflows/ci.yml)

Hand-written CUDA row-wise softmax kernels, a Triton baseline, benchmark
tooling, and Nsight profiling artifacts.

The main implementation is an online softmax kernel that fuses the max and
sum reductions into one pass using the Milakov & Gimelshein / FlashAttention
merge rule. The repo also includes a classical three-pass CUDA kernel and a
Triton row-wise kernel for comparison.

```text
CUDA online f32/f16 -> nvcc --use_fast_math -> libsoftmax_kernels.so -> ctypes benchmark
CUDA naive f32      -> nvcc --use_fast_math -> libsoftmax_kernels.so -> ctypes benchmark
Triton f32          -> triton.jit           -> PTX JIT               -> benchmark
```

## Results

Row-wise softmax on an NVIDIA GeForce RTX 5060 Ti (SM 12.0, GDDR7,
448 GB/s peak DRAM bandwidth). Time is the median of 200 CUDA-event-timed
launches after 50 untimed warmup iters; a 64 MB buffer is zeroed between
each launch to flush L2 so the bandwidth numbers reflect DRAM-cold traffic.

| Shape      | Backend            | ms (med) | GB/s | % peak BW |
|------------|--------------------|---------:|-----:|----------:|
| 1024x4096  | `hand_online_f32`  |   0.091  |  371 |     82.7% |
| 1024x4096  | `hand_naive_f32`   |   0.093  |  360 |     80.3% |
| 1024x4096  | `hand_online_f16`  |   0.047  |  356 |     79.4% |
| 1024x4096  | `triton_f32`       |   0.089  |  379 |     84.6% |
| 4096x4096  | `hand_online_f32`  |   0.353  |  380 |     84.9% |
| 4096x4096  | `hand_naive_f32`   |   0.359  |  374 |     83.5% |
| 4096x4096  | `hand_online_f16`  |   0.181  |  371 |     82.9% |
| 4096x4096  | `triton_f32`       |   0.349  |  385 |     85.9% |
| 8192x8192  | `hand_online_f32`  |   1.422  |  378 |     84.3% |
| 8192x8192  | `hand_naive_f32`   |   1.428  |  376 |     83.9% |
| 8192x8192  | `hand_online_f16`  |   0.709  |  379 |     84.5% |
| 8192x8192  | `triton_f32`       |   1.391  |  386 |     86.2% |

Full sweep: [docs/results.md](docs/results.md). Machine-readable:
[docs/results.json](docs/results.json) and [docs/results.csv](docs/results.csv).

## Build

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target softmax_kernels -j
```

The build is optional on hosts without `nvcc`: CMake configures and prints a
skip message, while Python tests skip GPU kernel checks unless the shared
library is available.

## Python Setup

```bash
python -m pip install -e ".[dev,triton]"
```

The `triton` extra is optional and only used by the Triton benchmark column.

## Correctness

CPU-only hosts:

```bash
python -m pytest -q
```

GPU hosts after building the shared library:

```bash
SOFTMAX_KERNELS_LIB=build/lib/libsoftmax_kernels.so python -m pytest -q
```

The tests compare the CUDA kernels against `torch.softmax`, cover numerical
stability for large exponents, exercise f16 accumulation, and validate edge
shapes across dispatch boundaries.

## Benchmark

```bash
python -m benchmarks.softmax_gpu_bench \
  --shapes 1024x4096 4096x4096 8192x8192 \
  --md docs/results.md
```

Useful options:

- `--include-torch`: add a PyTorch reference column.
- `--no-flush-l2`: measure warm-cache behavior instead of DRAM-cold traffic.
- `--json`, `--csv`, `--md`: write machine-readable or Markdown output.

## Profiling

Committed artifacts:

- [docs/profiling/softmax_online_ncu.md](docs/profiling/softmax_online_ncu.md)
- [docs/profiling/softmax_nsys.md](docs/profiling/softmax_nsys.md)
- [docs/profiling/roofline.md](docs/profiling/roofline.md)

Regenerate the roofline plot:

```bash
python -m benchmarks.softmax_gpu_bench --json docs/results.json
python docs/profiling/make_roofline.py
```

## Repository Map

- `kernels/`: CUDA kernels, C ABI header, and Python ctypes loader.
- `benchmarks/`: benchmark and profiling entrypoints.
- `tests/`: correctness and numerical-stability tests.
- `docs/results.*`: benchmark sweep outputs.
- `docs/profiling/`: Nsight summaries, raw reports, and roofline plot.
