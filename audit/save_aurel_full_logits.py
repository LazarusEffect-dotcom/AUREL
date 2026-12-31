import json
import numpy as np
from pathlib import Path
from aurel import AurelEngine

MODEL = Path("Models/SmolLM2-1.7B")
OUTPUT = Path("audit/aurel_full_logits_1_7b.npz")

prompt = "Artificial intelligence is transforming the world because"

engine = AurelEngine(
    str(MODEL),
    backend="cpu_avx2",
    max_context_length=128
)

try:
    token_ids = engine.encode(prompt, add_bos=False)

    print("Input token IDs:", token_ids)

    logits = engine.forward_logits(token_ids)

    print("Logits shape:", logits.shape_string())

    array = logits.to_numpy()

    print("Array shape:", array.shape)
    print("Array dtype:", array.dtype)
    print("All finite:", bool(np.isfinite(array).all()))

    final_logits = array[-1].astype(np.float32)

    np.savez_compressed(
        OUTPUT,
        logits=final_logits,
        input_token_ids=np.array(token_ids, dtype=np.int64),
        prompt=np.array(prompt)
    )

    print("Saved:", OUTPUT)
    print("Saved vector elements:", final_logits.size)

finally:
    engine.unload()
