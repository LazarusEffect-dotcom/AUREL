# AUREL Benchmarks & Performance Methodology

AUREL follows `constraint.md` Section 8 and `engineer.md` Section 7: **correctness precedes optimization**, **no unsupported speed claims**, and **every measurement must record hardware, OS, model, dtype, backend, context length, latency, throughput, and memory usage**.

## 1. Reproducible Benchmark Commands

### Native C++20 Benchmark Suite (`aurel_bench`)

Build in Release mode first (optimizations enabled):

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DAUREL_BUILD_BENCHMARKS=ON
cmake --build build --target aurel_bench
```

Run the native operator, memory pool, and Transformer KV-cache/batching suite:

```powershell
# Human-readable summary table
.\build\aurel_bench.exe --warmup 2 --iters 5

# Structured JSON saved to disk
.\build\aurel_bench.exe --json --output benchmarks\native_results.json --warmup 2 --iters 5
```

### Combined Native + Python SDK End-to-End Runner

```powershell
python benchmarks\run_benchmarks.py --suite all --output benchmarks\results.json --markdown
```

Or via the AUREL CLI:

```powershell
python -m cli.aurel_cli bench --suite all --output benchmarks\results.json
```

## 2. What Each Benchmark Measures

1. **MatMul (`256x256`, `512x512`)**:
   - `CpuScalar` baseline vs `CpuAvx2` (when available).
   - Records mean latency (ms), GFLOPS (`2 * M * N * K / (ms * 1e6)`), speedup vs scalar, and `max_abs_diff` vs `CpuScalar`.
2. **Quantized Linear (`[16, 256] x [256, 256]^T`)**:
   - Compares `FP32`, `FP16`, `BF16`, `Q8_0`, and `Q4_0` across `CpuScalar` and `CpuAvx2`.
   - Records latency (ms), weight storage bytes, compression ratio vs FP32, and `max_abs_diff` vs FP32 scalar reference.
3. **Attention (`seq_len = 128, 256`, `heads = 4`, `head_dim = 32`)**:
   - Compares `attention_naive` vs `attention_tiled` (Flash-style online softmax, `block_size = 64`).
   - Records latency (ms), score-matrix vs tiled scratch memory overhead (bytes), and `max_abs_diff`.
4. **Scratch Allocator (`MemoryPool` vs raw heap)**:
   - Measures 1,000 sequential 64 KiB scratch tensor allocations.
   - Records heap vs pool latency (ms), speedup, `pool_hits`, `pool_misses`, hit rate (%), and `peak_in_use_bytes`.
5. **Transformer Inference (KV-Cache vs Full Recompute & Single vs Batched)**:
   - Runs a deterministic Charlatan decoder model (`vocab=64`, `hidden=64`, `inter=128`, `layers=2`, `heads=4`, `context=128`), honoring `--warmup` and `--iters`.
   - Records load time (ms), estimated memory bytes, isolated host peak RSS (`peak_rss_bytes` via `--transformer-only`, `peak_rss_isolated=true`) alongside combined suite peak RSS (`suite_peak_rss_bytes`), prefill latency (ms), decode latency (ms), tokens/sec, KV-cache speedup vs full recompute, exact greedy token-match verification, and `batch=1` vs `batch=4` throughput.
6. **Multi-Architecture SDK End-to-End (`run_benchmarks.py`)**:
   - Benchmarks `Charlatan v1`, `Llama-3 GQA`, and `Qwen2 (QKV bias)` across `Safetensors FP32`, `Safetensors FP16`, and `GGUF Q8_0` on `cpu_scalar` and `cpu_avx2`.
   - Records per-run timing, estimated memory, current RSS (`process_rss_bytes`), and shared-process peak RSS (`process_lifetime_peak_rss_bytes` with `peak_rss_isolated=false`).

## 3. Recorded Baseline Results (Observed Release Build)

Measured directly via `.\build\aurel_bench.exe` and `python benchmarks/run_benchmarks.py --suite all --output benchmarks/results/latest_benchmarks.json`:

### Recorded Environment

- **Date (UTC)**: `2026-12-26T11:09:11Z`
- **OS / Compiler / Build Type**: `Windows 11 AMD64 / GCC 15.2.0 (MSYS2 UCRT64) / CMake Release (Ninja)`
- **CPU / SIMD**: `Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz` (`AVX2=true`, `FMA=true`, `F16C=true`, 12 logical cores)
- **GPU / CUDA**: `CUDA toolkit not installed (AUREL_CUDA_ENABLED=0; cuda_runtime_available=false)`
- **Host RAM**: `7.87 GiB total` (`8,449,048,576 bytes`)
- **Python**: `3.13.2`

### Native Operator & Runtime Benchmarks (`aurel_bench.exe`)

#### MatMul (`CpuScalar` vs `CpuAvx2`)

| Shape | Scalar (ms) | Scalar (GF/s) | AVX2 (ms) | AVX2 (GF/s) | Speedup | Max Abs Diff |
|---|---:|---:|---:|---:|---:|---:|
| `256x256` | 2.213 | 15.161 | 0.943 | 35.597 | 2.35x | `3.58e-07` |
| `512x512` | 19.164 | 14.008 | 7.799 | 34.420 | 2.46x | `7.15e-07` |

#### Quantized Linear (`[16, 256] x [256, 256]^T`)

| DType | Backend | Latency (ms) | Weight Bytes | Compression vs FP32 | Max Abs Diff vs FP32 Scalar |
|---|---|---:|---:|---:|---:|
| `FP32` | `cpu_scalar` | 0.868 | 262,144 | 1.000x | `0.00e+00` |
| `FP32` | `cpu_avx2` | 0.046 | 262,144 | 1.000x | `1.13e-06` |
| `FP16` | `cpu_scalar` | 1.677 | 131,072 | 2.000x | `4.15e-04` |
| `FP16` | `cpu_avx2` | 0.064 | 131,072 | 2.000x | `4.15e-04` |
| `BF16` | `cpu_scalar` | 0.876 | 131,072 | 2.000x | `3.52e-03` |
| `BF16` | `cpu_avx2` | 0.081 | 131,072 | 2.000x | `3.52e-03` |
| `Q8_0` | `cpu_scalar` | 0.600 | 69,632 | 3.765x | `7.41e-03` |
| `Q8_0` | `cpu_avx2` | 0.116 | 69,632 | 3.765x | `7.41e-03` |
| `Q4_0` | `cpu_scalar` | 0.392 | 36,864 | 7.111x | `1.55e-01` |
| `Q4_0` | `cpu_avx2` | 0.131 | 36,864 | 7.111x | `1.55e-01` |

#### Attention (`attention_naive` vs Flash-style `attention_tiled`, `heads=4`, `head_dim=32`, `block_size=64`)

| SeqLen | Naive (ms) | Tiled (ms) | Naive Score Matrix (B) | Tiled Live Scratch (B) | Max Abs Diff |
|---:|---:|---:|---:|---:|---:|
| `128` | 1.137 | 0.578 | 65,536 | 66,304 | `2.98e-08` |
| `256` | 4.510 | 2.043 | 262,144 | 66,304 | `3.35e-08` |

> Tiled live scratch footprint is fixed at `(2 * B^2 + 4 * B * D + B) * sizeof(float) + B * sizeof(double) = 66,304 B` (`O(1)` with respect to sequence length `S`), whereas naive score storage scales quadratically (`S^2 * 4 B`).

#### Scratch Allocator (`MemoryPool` vs Raw Heap, 1,000 x 65,536 B)

- **Raw Heap**: `0.428 ms` | **MemoryPool**: `0.315 ms` (**1.36x speedup**)
- **Hit Rate**: `99.90%` (`999` hits, `1` miss, `peak_in_use_bytes = 65,536 B`)

#### Transformer Inference (`charlatan-v1-bench`, `backend=cpu_avx2`, `context=128`, `prompt=16`, `decode=24`)

- **Load Time**: `0.115 ms` | **Estimated Memory**: `3,509,504 B` | **Isolated Peak RSS**: `6,127,616 B` (`suite_peak_rss_bytes = 11,857,920 B`)
- **KV-Cache Decode**: prefill `0.190 ms`, decode `2.096 ms`, total `2.286 ms` (`11,450.0 tok/s`)
- **Full-Recompute Decode**: total `7.345 ms` (`3,267.4 tok/s`) — **3.21x KV-cache speedup**, `ExactMatch = YES`
- **Batching (4x sequences)**: Single `7.746 ms` (`12,392.9 tok/s`) vs Batched `batch=4` `7.671 ms` (`12,515.4 tok/s`)

### Multi-Architecture End-to-End SDK Benchmarks (`context=64`, `prompt=4`, `decode=16`)

| Model | Format | DType | Backend | Load (ms) | Prefill (ms) | Decode (ms) | Tok/s | Est. Mem (B) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `charlatan_v1` | `safetensors` | `FP32` | `cpu_scalar` | 14.67 | 0.18 | 1.09 | 14,709 | 887,424 |
| `charlatan_v1` | `safetensors` | `FP32` | `cpu_avx2` | 2.44 | 0.12 | 0.98 | 16,277 | 887,424 |
| `charlatan_v1` | `safetensors` | `FP16` | `cpu_avx2` | 2.46 | 0.09 | 0.98 | 16,287 | 837,952 |
| `charlatan_v1` | `gguf` | `Q8_0` | `cpu_avx2` | 0.49 | 0.09 | 1.02 | 15,742 | 815,232 |
| `llama3_gqa` | `safetensors` | `FP32` | `cpu_avx2` | 2.46 | 0.10 | 1.00 | 16,018 | 739,968 |
| `llama3_gqa` | `safetensors` | `FP16` | `cpu_avx2` | 2.48 | 0.08 | 0.99 | 16,158 | 698,688 |
| `llama3_gqa` | `gguf` | `Q8_0` | `cpu_avx2` | 0.46 | 0.09 | 1.00 | 15,960 | 679,808 |
| `qwen2_bias` | `safetensors` | `FP32` | `cpu_scalar` | 12.16 | 0.14 | 1.12 | 14,300 | 748,672 |
| `qwen2_bias` | `safetensors` | `FP16` | `cpu_avx2` | 2.52 | 0.09 | 1.01 | 15,773 | 703,040 |
| `qwen2_bias` | `gguf` | `Q8_0` | `cpu_avx2` | 0.47 | 0.09 | 1.03 | 15,569 | 682,496 |

> Note: Synthetic end-to-end models use small dimensions (`hidden=32..64`, `layers=2`) for fast deterministic cross-architecture verification; real multi-billion-parameter model throughput scales proportionally with parameter count and memory bandwidth.
