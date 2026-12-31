# Memory & Resource Footprint Audit (`Complete_1`)

**Primary Evidence Artifacts:**
- [phase6_memory_audit.json](../results/memory/phase6_memory_audit.json)
- [phase6_performance_benchmarks.json](../results/performance/phase6_performance_benchmarks.json)
- [phase4_kv_correctness.json](../results/kv_cache/phase4_kv_correctness.json)
- [environment_and_checkpoint.json](../results/environment/environment_and_checkpoint.json)

---

## 1. Executive Memory Verdict

- **Zero-Copy Safetensors `mmap` Works on All Linear Projections:** On SmolLM2-1.7B (`3,422,777,952` B file), AUREL maps **`3,221,225,472` B (`3,072.00 MiB` = exact `3.000 GiB`)** directly read-only from disk with zero weight duplication, allowing full in-memory inference on a `7.87 GiB` host (`3,693.4 MiB` peak RSS) where Hugging Face FP32 is forced into disk offloading.
- **Confirmed Heap Waste (`DEF-007`):** Unconditional FP32 promotion of `token_embeddings` (and tied `lm_head`) allocates **`402,653,184` B (`384.00 MiB` / `402.65 MB`)** of private owned heap on SmolLM2-1.7B (total `owned_bytes = 403,054,592` B = `384.38 MiB` including `401,408` B of 49 FP32 norm vectors) and **`113,246,208` B (`108.00 MiB`)** on SmolLM2-135M (`owned_bytes = 113,386,752` B = `108.13 MiB`).
- **Zero Memory Leaks Verified:** Every profiled generation across Phase IV (10/10 runs) and Phase VI recorded **`temp_tensor_unfreed_bytes == 0`**. Calling `engine.unload()` + `clear_memory_pool()` on SmolLM2-1.7B cleanly dropped process RSS from **`3,693.4 MiB` peak (`3,484.7 MiB` post-gen) to `22.3 MiB`**, and private bytes from `419.1 MiB` to `19.0 MiB`.
- **3.0× Lower Peak RSS than HF FP32 (Apples-to-Apples 135M):** On SmolLM2-135M (in-memory), AUREL AVX2 peaked at **`405.4 MiB` RSS** (`138.3 MiB` private) vs. HF FP32 **`1,215.1 MiB` RSS** (`1,755.3 MiB` private) and HF BF16 **`709.6 MiB` RSS** (`1,372.1 MiB` private).

---

## 2. Weight Storage & `DEF-007` FP32 Promotion Accounting

| Metric | SmolLM2-1.7B (218 BF16 Tensors) | SmolLM2-135M (272 BF16 Tensors) | Exact Byte Derivation |
|---|---:|---:|---|
| On-Disk `model.safetensors` | `3,422,777,952` B (`3,264.22 MiB`) | `269,060,552` B (`256.60 MiB`) | Header + data section |
| `registry_bytes` (Data Section) | `3,422,752,768` B (`3,264.19 MiB`) | `269,030,016` B (`256.57 MiB`) | All BF16 params × 2 B |
| `mapped_bytes` (Zero-Copy `mmap`) | **`3,221,225,472` B (`3,072.00 MiB`)** | **`212,336,640` B (`202.50 MiB`)** | All Q/K/V/O + Gate/Up/Down projections kept native BF16 |
| `owned_bytes` (FP32 Heap Copies) | **`403,054,592` B (`384.38 MiB`)** | **`113,386,752` B (`108.13 MiB`)** | `token_embeddings` FP32 (`402,653,184` B / `113,246,208` B) + RMSNorms FP32 (`401,408` B / `140,544` B) |
| `total_resident_bytes` (`mapped + owned`) | `3,624,280,064` B (`3,456.38 MiB`) | `325,723,392` B (`310.63 MiB`) | Net extra weight RAM vs native BF16: `+201.53 MB` (`+192.19 MiB`) on 1.7B, `+56.69 MB` (`+54.07 MiB`) on 135M |
| `estimated_memory_bytes` (`ctx=512, B=1`) | `3,674,607,616` B (`3,504.38 MiB`) | `303,829,632` B (`289.75 MiB`) | **Underestimates 135M!** (`303.8 MB` estimate < `325.7 MB` resident weights alone due to `DEF-007`) |

**`ModelConfig::estimate_memory()` Gap & `INFO-003` Load Trap:**
1. `estimate_memory()` (`engine/loaders/config.cpp:641–708`) uses `registry.total_weight_bytes()` without adding the FP32 `token_embeddings` promotion cost (`DEF-007`).
2. Simultaneously, default `RuntimeLoadOptions` (`max_context_length=0 -> 8192`, `max_batch_size=8`, `max_host_memory_bytes=16 GiB`) causes SmolLM2-1.7B to estimate `3.42 GiB weights + 24.0 GiB KV + ~6.0 GiB scratch ≈ 33.4 GiB > 16.0 GiB`, throwing `ResourceLimitExceeded` unless the caller sets `max_batch_size=1` and/or lowers `max_context_length` (`INFO-003`).

---

## 3. KV-Cache Byte Formula & Measured Allocations

AUREL allocates FP32 CPU KV-cache tensors `[batch_size, capacity, num_kv_heads, head_dim]` for both K and V across all `num_hidden_layers`:

$$\text{KV Bytes} = 2 \times L \times B \times S \times H_{\text{kv}} \times D \times 4$$

- **SmolLM2-1.7B** (`L=24, H_kv=32, D=64, B=1`): **`393,216` B/token (`384.0 KiB/token`)**
- **SmolLM2-135M** (`L=30, H_kv=3, D=64, B=1`): **`46,080` B/token (`45.0 KiB/token`)**

| Model | Context / Case (`S = P + N`, `B = 1`) | Status | Exact KV-Cache Bytes | Human Size |
|---|---|---|---:|---:|
| **SmolLM2-1.7B** | `short_5_gen0` (`S = 5`, `DEF-019`) | Measured (Phase V) | `1,966,080` B | `1.875 MiB` |
| **SmolLM2-1.7B** | `short_5_gen4` (`S = 9`) | Measured (Phase VI) | `3,538,944` B | `3.375 MiB` |
| **SmolLM2-1.7B** | `short_5_gen8` (`S = 13`) | Measured (Phase III) | `5,111,808` B | `4.875 MiB` |
| **SmolLM2-1.7B** | `short_5_gen16` (`S = 21`) | Measured (Phase VI) | `8,257,536` B | `7.875 MiB` |
| **SmolLM2-1.7B** | `medium_34_gen16` (`S = 50`) | Measured (Phase VI) | `19,660,800` B | `18.750 MiB` |
| **SmolLM2-1.7B** | `S = 512` / `1024` / `2048` / `4096` / `8192` | Exact Formula | `201.3M` / `402.7M` / `805.3M` / `1.61G` / `3.22G` B | `192 MiB` / `384 MiB` / `768 MiB` / `1.50 GiB` / **`3.00 GiB`** |
| **SmolLM2-135M** | `short_5_gen16` (`S = 21`) | Measured (Phase VI) | `967,680` B | `0.923 MiB` |
| **SmolLM2-135M** | `medium_34_gen16` (`S = 50`) | Measured (Phase VI) | `2,304,000` B | `2.197 MiB` |
| **SmolLM2-135M** | `S = 8192` (`B = 1`) | Exact Formula (`cli inspect`) | `377,487,360` B | `360.00 MiB` |

*(Note: HF's `short_5_gen16` KV cache on 135M is `921,600` B FP32 and `460,800` B BF16 — 1 slot smaller than AUREL's `967,680` B because AUREL pre-allocates `P + N = 21` slots while only writing `P + N - 1 = 20` slots.)*

---

## 4. `MemoryPool` Scratch Reuse & Temporary Allocation Efficiency

| Audit Run | `pool_hits` | `pool_misses` | Hit Rate | `peak_in_use_bytes` | `total_allocated_bytes` | `cached_free` After Unload/Clear | `temp_tensor_unfreed_bytes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Phase IV 1.7B** (5 sequential runs) | `4,791` | `9` | **`99.81%`** | `6,208` B | `9,536` B | `0` B | **`0` (5/5 runs)** |
| **Phase IV 135M** (5 sequential runs) | `5,991` | `9` | **`99.85%`** | `6,208` B | `9,536` B | `0` B | **`0` (5/5 runs)** |
| **Phase VI 1.7B AVX2** (full bench) | `11,987` | `13` | **`99.89%`** (`100.0%` warm) | `28,032` B | `30,528` B | `0` B | **`0` (6/6 runs)** |
| **Phase VI 135M AVX2** (full bench) | `14,987` | `13` | **`99.91%`** (`100.0%` warm) | `28,032` B | `30,528` B | `0` B | **`0` (6/6 runs)** |

**Architecture Note:** `MemoryPool::global_scratch_pool()` is used exclusively by `ops::attention_tiled` (`28 KiB` peak live tile scratch, `100.0%` warm reuse). Layer intermediate activations (`q, k, v, hidden, gate, up, logits`) allocate via standalone `_aligned_malloc`/`_aligned_free` (`host_scratch_alloc_count = 1,168` / `8,022,912` B across a `medium_34_gen16` 1.7B run; peak live `5,849,360` B) and are 100% freed before return (`unfreed == 0`).

---

## 5. Full Process RSS & Private-Byte Lifecycle Across All 7 Stages

All numbers below come verbatim from `psutil` snapshots in [phase6_memory_audit.json](../results/memory/phase6_memory_audit.json) (matching native Win32 `GetProcessMemoryInfo`):

| Stage (Model / Engine) | Disk Offload | Before Load RSS / Priv (MiB) | After Load RSS / Priv (MiB) | After Gen RSS / Priv (MiB) | Peak Working Set (MiB) | After Unload RSS / Priv (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **`aurel_1_7b_avx2`** | No | `23.9` / `16.3` | `611.8` / `419.1` | `3,484.7` / `419.1` | **`3,693.4`** | **`22.3` / `19.0`** |
| **`aurel_1_7b_scalar`** | No | `24.5` / `16.6` | `612.6` / `420.1` | `3,463.5` / `419.2` | `3,463.6` | **`14.7` / `19.0`** |
| **`hf_1_7b_fp32_offload`** | **YES** | `407.9` / `1,078.0` | `356.9` / `4,371.5` | `2,529.7` / `4,413.2` | `3,623.2` | `1,756.6` / `3,581.3` |
| **`aurel_135m_avx2`** | No | `24.2` / `16.2` | `198.3` / `136.8` | `402.2` / `138.3` | **`405.4`** | **`27.2` / `20.1`** |
| **`aurel_135m_scalar`** | No | `24.1` / `16.3` | `198.1` / `136.6` | `401.7` / `137.6` | **`404.8`** | **`26.7` / `18.4`** |
| **`hf_135m_fp32`** | No | `407.0` / `1,077.5` | `958.9` / `1,772.9` | `975.0` / `1,755.3` | `1,215.1` | `975.0` / `1,755.3` |
| **`hf_135m_bf16`** | No | `408.6` / `1,078.5` | `444.4` / `1,399.7` | `705.8` / `1,372.1` | `709.6` | `449.2` / `1,115.0` |

**Notable Windows `mmap` Lifecycle Behavior:** On AUREL 1.7B, `After Load` RSS is only **`611.8 MiB`** (`419.1 MiB` private heap for `DEF-007` FP32 embeddings + tokenizer + Python) because Windows faults in the `3,072.0 MiB` read-only `mmap` weight pages lazily on the first forward pass (`After Gen` RSS rises to `3,484.7 MiB`, while `private_bytes` stays flat at **`419.1 MiB`** — confirming zero heap copies of the 3.0 GiB mapped projections!). Upon `engine.unload()`, unmapping the file and freeing owned tensors immediately reclaims `3.46 GiB` of RSS back to **`22.3 MiB`**.

---

## 6. Safe Operating Envelope on 8 GB (`7.87 GiB`) Hosts — SmolLM2-1.7B (`batch_size = 1`)

| `max_context_length` | Resident Weights (`mmap` + `owned`) | FP32 KV Cache (`B=1`) | Est. Activation + Process Overhead | Total Host Footprint | 7.87 GiB Host Risk Assessment |
|---:|---:|---:|---:|---:|---|
| **512** *(audited live)* | `3.375 GiB` | `0.188 GiB` | `~0.15 GiB` | **`~3.71 GiB`** | **SAFE** (empirically verified: `3,693.4 MiB` peak RSS) |
| **1,024** | `3.375 GiB` | `0.375 GiB` | `~0.20 GiB` | `~3.95 GiB` | **SAFE** (single process, no concurrent heavy apps) |
| **2,048** | `3.375 GiB` | `0.750 GiB` | `~0.30 GiB` | `~4.43 GiB` | **SAFE (MODERATE)** — recommended practical ceiling on 8 GB Windows |
| **4,096** | `3.375 GiB` | `1.500 GiB` | `~0.50 GiB` | `~5.38 GiB` | **CAUTION** — tight under Windows background RAM usage (`~2–3 GiB` OS); likely paging |
| **8,192** *(unverified live)* | `3.375 GiB` | `3.000 GiB` | `~0.80 GiB` | `~7.18 GiB` | **UNSAFE / UNVERIFIED ON 8 GB** — risks severe OS pagefile thrashing; requires >= 12–16 GB RAM |

*Fixing `DEF-007` reduces resident weights by `0.188 GiB` net (`0.375 GiB` private heap reclaimed), improving headroom across all context sizes.*
