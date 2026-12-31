import json
from pathlib import Path

import aurel
from transformers import AutoTokenizer

MODEL = Path(r".\Models\SmolLM2-1.7B")
PROMPT = "Artificial intelligence is transforming the world because"

# Load both tokenizers, without loading model weights.
hf = AutoTokenizer.from_pretrained(
    str(MODEL),
    local_files_only=True
)

native = aurel.Tokenizer.from_tokenizer_json(
    str(MODEL / "tokenizer.json")
)

# Encode identical prompt.
hf_ids = hf.encode(PROMPT, add_special_tokens=False)
aurel_ids = native.encode(PROMPT, add_bos=False)

# Decode both sequences.
hf_decoded = hf.decode(hf_ids, skip_special_tokens=False)
aurel_decoded = native.decode(aurel_ids, skip_special_tokens=False)

print("=" * 65)
print("AUREL vs HUGGING FACE TOKENIZER PARITY")
print("=" * 65)

print("\nPROMPT:")
print(PROMPT)

print("\nHUGGING FACE TOKEN IDs:")
print(hf_ids)

print("\nAUREL TOKEN IDs:")
print(aurel_ids)

print("\nTOKEN ID PARITY:", hf_ids == aurel_ids)
print("TOKEN COUNT PARITY:", len(hf_ids) == len(aurel_ids))

print("\nHUGGING FACE DECODE:")
print(repr(hf_decoded))

print("\nAUREL DECODE:")
print(repr(aurel_decoded))

print("\nDECODE PARITY:", hf_decoded == aurel_decoded)

# Previously observed IDs from the 16-token AUREL profile.
generated_ids = [
    357, 314, 253, 1835, 338, 416, 325, 4035,
    288, 2743, 897, 2729, 30, 657, 314, 253
]

print("\n" + "=" * 65)
print("AUREL GENERATED TOKEN DECODING")
print("=" * 65)

print("Token IDs:")
print(generated_ids)

print("\nHugging Face decoding:")
print(repr(hf.decode(generated_ids, skip_special_tokens=True)))

print("\nAUREL decoding:")
print(repr(native.decode(generated_ids, skip_special_tokens=True)))

print("\n" + "=" * 65)

result = {
    "hf_prompt_ids": hf_ids,
    "aurel_prompt_ids": aurel_ids,
    "prompt_id_parity": hf_ids == aurel_ids,
    "prompt_decode_parity": hf_decoded == aurel_decoded,
    "generated_ids": generated_ids,
    "hf_generated_decode": hf.decode(generated_ids, skip_special_tokens=True),
    "aurel_generated_decode": native.decode(generated_ids, skip_special_tokens=True)
}

Path(r".\audit\tokenizer_parity_1_7b.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("Report saved: audit\\tokenizer_parity_1_7b.json")
