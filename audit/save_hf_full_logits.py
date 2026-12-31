import gc
import json
import numpy as np
import torch

from pathlib import Path
from transformers import AutoModelForCausalLM

# ============================================================
# CONFIGURATION
# ============================================================

MODEL = Path("audit/hf_reference_smollm2_1_7b")

AUREL_REFERENCE = Path("audit/aurel_full_logits_1_7b.npz")
OUTPUT = Path("audit/hf_full_logits_1_7b.npz")

CPU_THREADS = 6

# ============================================================
# ENVIRONMENT
# ============================================================

torch.set_num_threads(CPU_THREADS)

print("=" * 65)
print("HUGGING FACE REFERENCE — SMOLLM2-1.7B")
print("=" * 65)

# ============================================================
# VALIDATE FILES
# ============================================================

checkpoint = MODEL / "model.safetensors"

if not MODEL.is_dir():
    raise FileNotFoundError(f"Model directory missing: {MODEL}")

if not checkpoint.is_file():
    raise FileNotFoundError(f"Checkpoint missing: {checkpoint}")

if not AUREL_REFERENCE.is_file():
    raise FileNotFoundError(f"AUREL reference missing: {AUREL_REFERENCE}")

print("\nModel directory:", MODEL.resolve())
print("Checkpoint size:", checkpoint.stat().st_size, "bytes")

# ============================================================
# LOAD EXACT AUREL INPUT
# ============================================================

saved = np.load(AUREL_REFERENCE)

token_ids = saved["input_token_ids"].astype(np.int64).tolist()

print("\nInput token IDs:", token_ids)
print("Input token count:", len(token_ids))

# ============================================================
# LOAD HUGGING FACE MODEL
# ============================================================

print("\nLoading Hugging Face model in BF16...")
print("CPU threads:", torch.get_num_threads())

model = AutoModelForCausalLM.from_pretrained(
    str(MODEL),
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    attn_implementation="eager",
    local_files_only=True,
    use_safetensors=True
)

model.eval()

print("\nModel loaded successfully.")
print("Parameter dtype:", next(model.parameters()).dtype)
print("Parameter device:", next(model.parameters()).device)

# ============================================================
# FORWARD PASS
# ============================================================

input_ids = torch.tensor([token_ids], dtype=torch.long)

print("\nCalculating next-token logits...")

with torch.inference_mode():
    outputs = model(
        input_ids=input_ids,
        use_cache=False
    )

    final_logits = (
        outputs.logits[0, -1, :]
        .float()
        .cpu()
        .numpy()
        .copy()
    )

# ============================================================
# VALIDATE OUTPUT
# ============================================================

print("\nLogits shape:", final_logits.shape)
print("Logits dtype:", final_logits.dtype)
print("All logits finite:", bool(np.isfinite(final_logits).all()))

if final_logits.shape != (49152,):
    raise RuntimeError(
        f"Unexpected logits shape: {final_logits.shape}"
    )

if not np.isfinite(final_logits).all():
    raise RuntimeError("NaN or Inf detected in Hugging Face logits.")

# ============================================================
# SAVE REFERENCE
# ============================================================

np.savez_compressed(
    OUTPUT,
    logits=final_logits,
    input_token_ids=np.array(token_ids, dtype=np.int64)
)

print("\nSaved:", OUTPUT)
print("Saved vector elements:", final_logits.size)

# ============================================================
# TOP 10 PREDICTIONS
# ============================================================

top_indices = np.argsort(final_logits)[-10:][::-1]

print("\nTOP 10 HUGGING FACE PREDICTIONS")
print("-" * 65)

for rank, token_id in enumerate(top_indices, start=1):
    print(
        f"{rank:2}. ID={token_id:6} "
        f"LOGIT={final_logits[token_id]:12.6f}"
    )

# ============================================================
# CLEANUP
# ============================================================

del outputs
del input_ids
del model

gc.collect()

print("\n" + "=" * 65)
print("HUGGING FACE REFERENCE EXTRACTION COMPLETED")
print("=" * 65)
