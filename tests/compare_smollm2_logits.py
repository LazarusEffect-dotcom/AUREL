
import torch
import numpy as np

from transformers import AutoTokenizer, AutoModelForCausalLM
from aurel import AurelEngine

MODEL = "./Models/SmolLM2-135M"
PROMPT = "The capital of France is"

print("Loading Hugging Face reference...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    local_files_only=True
)

reference = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.float32,
    local_files_only=True
).eval()

print("Loading AUREL...")

hf_ids = tokenizer.encode(
    PROMPT,
    add_special_tokens=False
)

with AurelEngine(
    MODEL,
    backend="cpu_scalar",
    max_context_length=512
) as engine:

    aurel_ids = engine.encode(
        PROMPT,
        add_bos=False
    )

    print("\nToken IDs:")
    print("Hugging Face:", hf_ids)
    print("AUREL:       ", aurel_ids)

    assert hf_ids == aurel_ids, "TOKENIZER MISMATCH"

    input_ids = torch.tensor([hf_ids], dtype=torch.long)

    print("\nRunning Hugging Face forward pass...")

    with torch.no_grad():
        hf_logits = reference(
            input_ids=input_ids
        ).logits[0].cpu().numpy()

    print("Running AUREL forward pass...")

    aurel_logits = engine.forward_logits(
        aurel_ids
    ).to_numpy()

    print("\nLogit shapes:")
    print("Hugging Face:", hf_logits.shape)
    print("AUREL:       ", aurel_logits.shape)

    assert hf_logits.shape == aurel_logits.shape, \
        "LOGIT SHAPE MISMATCH"

    difference = np.abs(hf_logits - aurel_logits)

    max_error = float(np.max(difference))
    mean_error = float(np.mean(difference))

    print("\nNumerical comparison:")
    print("Maximum absolute error:", max_error)
    print("Mean absolute error:   ", mean_error)

    hf_last = hf_logits[-1]
    aurel_last = aurel_logits[-1]

    print("\nTop 5 next-token predictions:")

    hf_top = np.argsort(hf_last)[-5:][::-1]
    aurel_top = np.argsort(aurel_last)[-5:][::-1]

    print("Hugging Face:", hf_top.tolist())
    print("AUREL:       ", aurel_top.tolist())

    print("\nFinal validation:")

    if np.allclose(
        aurel_logits,
        hf_logits,
        atol=2e-2,
        rtol=2e-2
    ):
        print("PASS: AUREL logits match Hugging Face.")
    else:
        print("FAIL: Numerical mismatch detected.")
        print("Do not proceed to performance optimisation yet.")
