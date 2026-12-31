import json
import numpy as np
from pathlib import Path
from aurel import AurelEngine

MODEL = Path("./Models/SmolLM2-1.7B")
PROMPT = "Artificial intelligence is transforming the world because"
OUTPUT = Path("./audit/aurel_next_token_1_7b.json")

engine = AurelEngine(
    str(MODEL),
    backend="cpu_avx2",
    max_context_length=128
)

try:
    print("\nLoading model and calculating next-token logits...")

    token_ids = engine.encode(PROMPT, add_bos=True)
    logits = engine.forward_logits(token_ids)
    array = np.asarray(logits.to_numpy())

    print("\nPROMPT:", PROMPT)
    print("INPUT TOKEN IDs:", token_ids)
    print("LOGITS SHAPE:", array.shape)
    print("LOGITS DTYPE:", array.dtype)
    print("ALL LOGITS FINITE:", bool(np.isfinite(array).all()))

    if array.ndim == 1:
        last_logits = array
    elif array.ndim == 2:
        last_logits = array[-1]
    elif array.ndim == 3:
        last_logits = array[0, -1]
    else:
        raise RuntimeError(f"Unexpected logits dimensions: {array.shape}")

    if not np.isfinite(last_logits).all():
        raise RuntimeError("Non-finite values found in next-token logits.")

    top_indices = np.argsort(last_logits)[-10:][::-1]

    results = []

    print("\nTOP 10 NEXT-TOKEN PREDICTIONS")
    print("-" * 65)

    for rank, token_id in enumerate(top_indices, start=1):
        token_id = int(token_id)
        score = float(last_logits[token_id])
        decoded = engine.decode([token_id], skip_special=False)

        item = {
            "rank": rank,
            "token_id": token_id,
            "logit": score,
            "decoded": decoded
        }

        results.append(item)

        print(
            f"{rank:2}. ID={token_id:6} "
            f"LOGIT={score:12.6f} "
            f"TOKEN={decoded!r}"
        )

    report = {
        "model": str(MODEL),
        "prompt": PROMPT,
        "input_token_ids": token_ids,
        "logits_shape": list(array.shape),
        "logits_dtype": str(array.dtype),
        "top_10": results
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nSaved:", OUTPUT)
    print("\nAUREL next-token extraction completed.")

finally:
    engine.unload()
