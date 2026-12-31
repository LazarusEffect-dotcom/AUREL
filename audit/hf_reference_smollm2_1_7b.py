import os
import sys
import json
import time
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = Path(r".\Models\SmolLM2-1.7B").resolve()
STAGE = Path(r".\audit\hf_reference_smollm2_1_7b").resolve()
PROMPT = "Artificial intelligence is transforming the world because"
MAX_NEW_TOKENS = 32

print("=" * 65)
print("HUGGING FACE REFERENCE — SmolLM2-1.7B")
print("=" * 65)

if not MODEL.exists():
    raise SystemExit(f"Model directory not found: {MODEL}")

free_gib = 0
try:
    import ctypes
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    free_gib = status.ullAvailPhys / (1024 ** 3)
except Exception:
    pass

print(f"Available physical RAM: {free_gib:.2f} GiB")

if free_gib and free_gib < 3.0:
    raise SystemExit("Safety stop: less than 3 GiB RAM available.")

if not __import__("importlib").util.find_spec("accelerate"):
    raise SystemExit(
        "Accelerate is required for low-memory loading. "
        "Install it with: python -m pip install accelerate"
    )

checkpoint = MODEL / "model.safetensors"
if not checkpoint.exists():
    checkpoint = MODEL / "model (1).safetensors"

if not checkpoint.exists():
    raise SystemExit("Could not locate the model Safetensors checkpoint.")

STAGE.mkdir(parents=True, exist_ok=True)

# Copy the small model/tokenizer metadata files.
metadata = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]

for name in metadata:
    src = MODEL / name
    if not src.exists():
        raise SystemExit(f"Required metadata file missing: {src}")
    shutil.copy2(src, STAGE / name)

# Create a hard link, not a 3.4 GB duplicate.
target = STAGE / "model.safetensors"
if target.exists():
    target.unlink()

os.link(checkpoint, target)

print(f"Checkpoint: {checkpoint.name}")
print("Reference checkpoint staged using a hard link.")
print(f"PyTorch: {torch.__version__}")
print(f"Transformers: {__import__('transformers').__version__}")

torch.set_num_threads(6)
torch.set_num_interop_threads(1)

print("\nLoading reference model in BF16...")
start = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    str(STAGE),
    local_files_only=True,
    use_fast=True
)

model = AutoModelForCausalLM.from_pretrained(
    str(STAGE),
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    local_files_only=True,
    attn_implementation="eager"
)

model.eval()
print(f"Model loaded in {time.perf_counter() - start:.2f} seconds")

inputs = tokenizer(PROMPT, return_tensors="pt")
print(f"\nPrompt: {PROMPT}")
print(f"Prompt token IDs: {inputs['input_ids'][0].tolist()}")

print("\nGenerating 32 tokens with greedy decoding...")
start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
        repetition_penalty=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )

elapsed = time.perf_counter() - start
new_ids = output[0, inputs["input_ids"].shape[1]:].tolist()
continuation = tokenizer.decode(new_ids, skip_special_tokens=True)

print("\n" + "=" * 65)
print("HUGGING FACE GENERATED RESPONSE")
print("=" * 65)
print(continuation)
print("\nGenerated token IDs:")
print(new_ids)
print(f"\nGenerated tokens: {len(new_ids)}")
print(f"Total generation time: {elapsed:.3f} seconds")
print(f"Generation throughput: {len(new_ids) / elapsed:.2f} tokens/sec")

result = {
    "prompt": PROMPT,
    "generated_token_ids": new_ids,
    "generated_text": continuation,
    "generated_tokens": len(new_ids),
    "generation_seconds": elapsed,
    "dtype": "bfloat16",
    "greedy": True
}

Path(r".\audit\hf_smollm2_1_7b_reference.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\nReference saved to:")
print(r".\audit\hf_smollm2_1_7b_reference.json")
