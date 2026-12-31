"""Regression tests for SmolLM2-135M autoregressive generation parity and BF16 GQA Llama.

Covers:
1. Synthetic BF16 GQA Llama (9 query heads, 3 KV heads, head_dim=64, tied embeddings)
   against an exact PyTorch FP32 reference across >64 tokens (crossing tiled attention's
   64-token KV block boundary) on both CpuScalar and CpuAvx2.
2. Real SmolLM2-135M checkpoint (skipped cleanly if Models/SmolLM2-135M is absent):
   - Exact prompt tokenizer ID parity against Hugging Face on all 5 canonical prompts.
   - Exact full-sequence logit agreement against HF float32 on CpuScalar and CpuAvx2.
   - Exact 32-token greedy generation parity on all 5 prompts (specifically reproducing
     the '2 + 2 =' step-2 and 'Python is a programming language that' step-26 regressions)
     across both CpuScalar and CpuAvx2.
   - Repeated-request and interleaved-prompt KV-cache isolation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from aurel import AurelEngine, GenerationConfig, is_backend_available
from tests.integration.model_factory import (
    SyntheticModelSpec,
    _build_decoder_weights,
    build_default_vocab,
    pytorch_reference_forward,
    pytorch_reference_greedy_generate,
    write_safetensors_model,
)

ROOT = Path(__file__).resolve().parents[2]
SMOLLM2_DIR = ROOT / "Models" / "SmolLM2-135M"

CANONICAL_PROMPTS = [
    "The capital of France is",
    "Water freezes at",
    "Once upon a time, in a small village,",
    "2 + 2 =",
    "Python is a programming language that",
]


def _round_weights_bf16(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Match exact BF16 checkpoint values represented in FP32."""
    return {
        name: torch.from_numpy(arr.astype(np.float32, copy=True)).to(torch.bfloat16).float().numpy()
        for name, arr in weights.items()
    }


@pytest.mark.parametrize("backend", ["cpu_scalar", "cpu_avx2"])
def test_synthetic_bf16_gqa_llama_multitile_parity(tmp_path: Path, backend: str) -> None:
    """Verify BF16 GQA (9/3 heads, head_dim=64, tied embeddings) parity past 64-token tile boundary."""
    if backend == "cpu_avx2" and not is_backend_available("cpu_avx2"):
        pytest.skip("CPU AVX2 backend not available on this host")

    cfg_dict = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "variant_tag": "llama-3",
        "vocab_size": 96,
        "hidden_size": 576,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 9,
        "num_key_value_heads": 3,
        "head_dim": 64,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-5,
        "rope_theta": 100000.0,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "attention_output_bias": False,
        "qk_norm": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    raw_weights = _build_decoder_weights(cfg_dict, seed=4242)
    bf16_weights = _round_weights_bf16(raw_weights)
    spec = SyntheticModelSpec(
        name="bf16_gqa_9_3_tied",
        config=cfg_dict,
        weights=bf16_weights,
        vocab=build_default_vocab(96),
        gguf_arch="llama",
    )
    model_dir = write_safetensors_model(
        tmp_path / f"bf16_gqa_{backend}",
        spec,
        dtype="BF16",
    )

    # Sequence of length 76 crosses the 64-token FlashAttention KV tile boundary.
    prompt_ids = [3 + (i % 40) for i in range(60)]
    gen_steps = 16

    ref_generated = pytorch_reference_greedy_generate(
        cfg_dict, bf16_weights, prompt_ids, max_new_tokens=gen_steps, ignore_eos=False
    )
    ref_full_logits = pytorch_reference_forward(cfg_dict, bf16_weights, prompt_ids + ref_generated)

    with AurelEngine(str(model_dir), backend=backend, max_context_length=256) as eng:
        au_full_logits = eng.forward_logits(prompt_ids + ref_generated).to_numpy()
        max_err = float(np.max(np.abs(au_full_logits - ref_full_logits)))
        assert max_err < 1e-3, f"{backend} BF16 GQA full-sequence max_err={max_err}"

        cfg = GenerationConfig(
            max_new_tokens=gen_steps,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
        )
        res1 = eng.generate_tokens(prompt_ids, cfg)
        res2 = eng.generate_tokens(prompt_ids, cfg)

        assert res1.generated_token_ids == ref_generated
        assert res2.generated_token_ids == ref_generated


@pytest.fixture(scope="module")
def smollm2_hf_reference(tmp_path_factory: pytest.TempPathFactory):
    """Extract HF SmolLM2-135M FP32 reference in an isolated subprocess.

    Running Transformers in a child process guarantees:
    1. Zero mutation of the pytest process's torch.serialization safe-globals allowlist
       (required by security.md Section 2 / pytorch_importer tests).
    2. Complete OS-level release of HF model RAM before AUREL tests run on 8 GB hosts.
    """
    if not (SMOLLM2_DIR / "model.safetensors").is_file():
        pytest.skip(f"SmolLM2-135M checkpoint not found at {SMOLLM2_DIR}")

    out_dir = tmp_path_factory.mktemp("smollm2_hf_ref")
    meta_path = out_dir / "ref_meta.json"
    logits_path = out_dir / "ref_logits.npz"

    helper_code = r"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

if importlib.util.find_spec("transformers") is None:
    sys.exit(42)

import transformers

model_dir = sys.argv[1]
meta_path = Path(sys.argv[2])
logits_path = Path(sys.argv[3])
prompts = json.loads(sys.argv[4])

tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
try:
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True
    )
except TypeError:
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, local_files_only=True
    )
model.eval()
assert next(model.parameters()).dtype == torch.float32

meta = {}
logits_dict = {}
with torch.inference_mode():
    for idx, prompt in enumerate(prompts):
        inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        prompt_ids = inp["input_ids"][0].tolist()
        last_logits = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].cpu().numpy()
        gen_out = model.generate(
            input_ids=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            max_new_tokens=32,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = gen_out[0, len(prompt_ids):].tolist()
        key = f"p{idx}"
        meta[prompt] = {
            "key": key,
            "prompt_ids": prompt_ids,
            "gen_ids_32": gen_ids,
        }
        logits_dict[key] = last_logits.astype(np.float32)

meta_path.write_text(json.dumps(meta), encoding="utf-8")
np.savez(logits_path, **logits_dict)
"""

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            helper_code,
            str(SMOLLM2_DIR),
            str(meta_path),
            str(logits_path),
            json.dumps(CANONICAL_PROMPTS),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 42:
        pytest.skip("transformers package not installed")
    assert proc.returncode == 0, (
        f"HF reference subprocess failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(logits_path) as npz:
        reference_data = {
            prompt: {
                "prompt_ids": info["prompt_ids"],
                "gen_ids_32": info["gen_ids_32"],
                "last_logits": np.array(npz[info["key"]], copy=True),
            }
            for prompt, info in meta.items()
        }
    return reference_data


@pytest.mark.parametrize("backend", ["cpu_scalar", "cpu_avx2"])
def test_smollm2_multiprompt_generation_and_isolation_parity(
    smollm2_hf_reference: dict[str, dict],
    backend: str,
) -> None:
    """Regression test for SmolLM2-135M 5-prompt greedy parity, logits, and request isolation."""
    if backend == "cpu_avx2" and not is_backend_available("cpu_avx2"):
        pytest.skip("CPU AVX2 backend not available on this host")

    cfg = GenerationConfig(
        max_new_tokens=32,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
    )

    with AurelEngine(str(SMOLLM2_DIR), backend=backend, max_context_length=512) as eng:
        for prompt in CANONICAL_PROMPTS:
            ref = smollm2_hf_reference[prompt]
            aurel_prompt_ids = eng.encode(prompt, add_bos=True)
            assert aurel_prompt_ids == ref["prompt_ids"], f"Tokenizer mismatch on {prompt!r}"

            # Full-sequence last-position logits parity
            au_last = eng.forward_logits(aurel_prompt_ids).to_numpy()[-1]
            max_err = float(np.max(np.abs(au_last - ref["last_logits"])))
            assert max_err < 1e-3, f"[{backend}] {prompt!r} max_logit_err={max_err}"

            # 32-token greedy generation parity
            out = eng.generate(prompt, cfg)
            assert out.generated_token_ids == ref["gen_ids_32"], (
                f"[{backend}] Generation mismatch on {prompt!r}"
            )
            assert out.finish_reason == "length"

        # Repeated-request and cross-prompt KV-cache isolation check
        math_a = eng.generate("2 + 2 =", cfg).generated_token_ids
        py_mid = eng.generate("Python is a programming language that", cfg).generated_token_ids
        math_b = eng.generate("2 + 2 =", cfg).generated_token_ids
        assert math_a == math_b == smollm2_hf_reference["2 + 2 ="]["gen_ids_32"]
        assert py_mid == smollm2_hf_reference["Python is a programming language that"]["gen_ids_32"]
