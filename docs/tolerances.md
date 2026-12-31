# AUREL Numerical Tolerance Specification

Every optimization, dtype conversion, and backend implementation in AUREL must preserve numerical accuracy against the `CpuScalar` FP32 reference backend and independent PyTorch/NumPy references within explicit per-operator and per-dtype tolerances (`engineer.md` Section 6, `constraint.md` Section 6).

## 1. Per-Operator Tolerances (FP32 — `CpuScalar` & `CpuAvx2` vs PyTorch/NumPy)

| Operator | Max Abs Error (`atol`) | Relative Error (`rtol`) | Notes |
|---|---:|---:|---|
| `add`, `sub`, `mul` | `1e-6` | `1e-6` | Exact elementwise arithmetic; AVX2 matches scalar to ULP. |
| `div`, `scale` | `1e-5` | `1e-5` | Finite divisor/factor validated; zero-division rejected. |
| `transpose_2d` | `0.0` | `0.0` | Bit-exact element permutation. |
| `embedding` | `1e-6` | `1e-6` | Bit-exact for FP32 weights; conversion tol applies for FP16/BF16/Q8_0. |
| `matmul` (2D & batched) | `1e-4` | `1e-4` | Accounts for FMA contraction and SIMD reduction order in AVX2/CUDA. |
| `linear` (FP32 weight) | `1e-4` | `1e-4` | FMA accumulation vs scalar left-to-right reduction. |
| `softmax` | `1e-5` | `1e-5` | Max-shifted log-sum-exp formulation; must remain finite on `[-1e3, +1e3]`. |
| `silu`, `gelu`, `swiglu` | `1e-5` | `1e-5` | `gelu` uses exact `erf` (`0.5 * x * (1 + erf(x / sqrt(2)))`). |
| `rmsnorm`, `layernorm` | `1e-5` | `1e-5` | Explicit `eps > 0` required; variance accumulated in FP32/FP64. |
| `rope` | `1e-5` | `1e-5` | Inverse frequencies and angles computed in FP64 (`double`). |
| `attention_naive` | `1e-4` | `1e-4` | Causal & non-causal, MHA & GQA. |
| `attention_tiled` vs `attention_naive` | `1e-5` | `1e-5` | Online-softmax tiled Flash-style attention matches naive score matrix. |

## 2. Per-DType & Quantization Tolerances

| DType | Round-Trip Dequant `atol` | Linear Output vs FP32 Ref `atol` | End-to-End Logits vs PyTorch FP32 `atol` | Storage Footprint vs FP32 |
|---|---:|---:|---:|---|
| `FP32` | `0.0` | `1e-4` | `1e-4` | `1.00x` (4 bytes/elem) |
| `FP16` | `1e-3` | `5e-3` | `5e-3` | `0.50x` (2 bytes/elem) |
| `BF16` | `1e-2` | `2e-2` | `2e-2` | `0.50x` (2 bytes/elem) |
| `Q8_0` (block=32) | `1e-2` | `5e-2` | `5e-2` | `0.266x` (34 bytes / 32 elems) |
| `INT8` (per-row) | `1e-2` | `5e-2` | `5e-2` | `~0.25x` (1 byte/elem + 4B/row) |
| `Q4_0` (block=32) | `1.5e-1` | `2.5e-1` | `2.5e-1` | `0.141x` (18 bytes / 32 elems) |
| `INT4` (per-row) | `1.5e-1` | `2.5e-1` | `2.5e-1` | `~0.125x` (0.5 byte/elem + 4B/row) |

> Note: Quantization linear tolerances assume normalized weights with standard deviation `<= 0.3` and input activations with standard deviation `<= 0.5` (matching typical Transformer projection layers). Wider input distributions scale absolute error proportionally to `||x||_2 * ||w||_inf`.

## 3. Backend Equivalence Requirements

| Backend Pair | Requirement |
|---|---|
| `CpuAvx2` vs `CpuScalar` (FP32 ops) | `max_abs_diff <= 1e-4` for matmul/linear/attention; `<= 1e-5` for elementwise/norm/activations. |
| `CpuAvx2` vs `CpuScalar` (greedy decode) | Identical argmax token sequence on well-conditioned test models. |
| Prefill vs Incremental KV-Cache Decode | Logits at step `t` match full-sequence recompute within `1e-4` (FP32), producing identical greedy token IDs. |
| `Cuda` vs `CpuScalar` (when compiled & available) | Same per-operator tolerances as `CpuAvx2` (`<= 1e-4` matmul/linear, `<= 1e-5` elementwise/norm). |

## 4. Automated Verification

All tolerances above are enforced in:
- C++ GoogleTest: `tests/unit/test_tensor_core.cpp`, `tests/unit/test_backends_quant.cpp`, `tests/compatibility/test_architectures.cpp`.
- Python pytest: [`tests/unit/test_python_reference.py`](../tests/unit/test_python_reference.py) and [`tests/compatibility/test_arch_pytorch_ref.py`](../tests/compatibility/test_arch_pytorch_ref.py).
