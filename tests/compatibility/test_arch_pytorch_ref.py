"""Multi-architecture & multi-format compatibility verification vs PyTorch reference.

Validates ALL 6 architecture variants:
- Charlatan v1 (RMSNorm, MHA, SwiGLU, untied)
- Charlatan v2 (RMSNorm, GQA, QK-norm, SwiGLU, tied)
- Llama-2 style (MHA, theta=10000, untied)
- Llama-3 style (GQA, theta=500000, tied)
- Qwen2 style (GQA, REQUIRED QKV bias, theta=1000000, untied)
- Qwen2.5 style (GQA, REQUIRED QKV bias, theta=1000000, tied)

Across Safetensors (FP32, FP16), PyTorch-imported -> Safetensors, and GGUF v3
(F32, F16, Q8_0) on both CpuScalar and CpuAvx2 backends.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aurel import (
    AurelEngine,
    BackendType,
    GenerationConfig,
    convert_pytorch_to_safetensors,
    is_backend_available,
)
from tests.integration.model_factory import (
    SyntheticModelSpec,
    all_architecture_specs,
    pytorch_reference_forward,
    pytorch_reference_greedy_generate,
    write_gguf_model,
    write_pytorch_checkpoint,
    write_safetensors_model,
)

ALL_SPECS = all_architecture_specs()
PROMPT_IDS = [1, 3, 4, 5, 6]


@pytest.mark.parametrize("spec", ALL_SPECS, ids=[s.name for s in ALL_SPECS])
def test_safetensors_fp32_fp16_matches_pytorch_and_avx2(
    tmp_path: Path, spec: SyntheticModelSpec
) -> None:
    ref_logits = pytorch_reference_forward(spec.config, spec.weights, PROMPT_IDS)
    ref_greedy = pytorch_reference_greedy_generate(
        spec.config, spec.weights, PROMPT_IDS, max_new_tokens=6, ignore_eos=True
    )

    # 1. Safetensors FP32
    st_fp32_dir = write_safetensors_model(tmp_path / f"{spec.name}_st_fp32", spec, dtype="FP32")
    with AurelEngine(st_fp32_dir, backend=BackendType.CpuScalar) as eng_scalar:
        scalar_logits = eng_scalar.forward_logits(PROMPT_IDS).to_numpy()
        np.testing.assert_allclose(scalar_logits, ref_logits, atol=1e-4)

        wmap = eng_scalar.weight_map()
        assert len(wmap) > 0
        assert all(entry["present"] for entry in wmap if not entry["optional"])

        gen_out = eng_scalar.generate_tokens(
            PROMPT_IDS,
            GenerationConfig(max_new_tokens=6, temperature=0.0, ignore_eos=True),
        )
        assert gen_out.generated_token_ids == ref_greedy

    if is_backend_available(BackendType.CpuAvx2):
        with AurelEngine(st_fp32_dir, backend=BackendType.CpuAvx2) as eng_avx2:
            avx2_logits = eng_avx2.forward_logits(PROMPT_IDS).to_numpy()
            np.testing.assert_allclose(avx2_logits, scalar_logits, atol=1e-4)
            avx2_gen = eng_avx2.generate_tokens(
                PROMPT_IDS,
                GenerationConfig(max_new_tokens=6, temperature=0.0, ignore_eos=True),
            )
            assert avx2_gen.generated_token_ids == ref_greedy

    # 2. Safetensors FP16
    st_fp16_dir = write_safetensors_model(tmp_path / f"{spec.name}_st_fp16", spec, dtype="FP16")
    with AurelEngine(st_fp16_dir, backend="auto") as eng_fp16:
        fp16_logits = eng_fp16.forward_logits(PROMPT_IDS).to_numpy()
        np.testing.assert_allclose(fp16_logits, ref_logits, atol=5e-3)


@pytest.mark.parametrize("spec", ALL_SPECS, ids=[s.name for s in ALL_SPECS])
def test_pytorch_import_to_safetensors_matches_reference(
    tmp_path: Path, spec: SyntheticModelSpec
) -> None:
    ref_logits = pytorch_reference_forward(spec.config, spec.weights, PROMPT_IDS)
    pt_dir = tmp_path / f"{spec.name}_pt_src"
    pt_path, cfg_path = write_pytorch_checkpoint(pt_dir, spec, wrapped=(spec.name.endswith("v2")))

    converted_dir = tmp_path / f"{spec.name}_pt_converted"
    conv_res = convert_pytorch_to_safetensors(pt_path, converted_dir, config_path=cfg_path)
    assert conv_res["weights_only_enforced"] is True
    # Copy tokenizer.json so text encoding works if desired
    (converted_dir / "tokenizer.json").write_text(
        (pt_dir / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    with AurelEngine(converted_dir, backend="auto") as eng:
        logits = eng.forward_logits(PROMPT_IDS).to_numpy()
        np.testing.assert_allclose(logits, ref_logits, atol=1e-4)


@pytest.mark.parametrize("spec", ALL_SPECS, ids=[s.name for s in ALL_SPECS])
@pytest.mark.parametrize(
    ("gguf_dtype", "atol"),
    [("F32", 1e-4), ("F16", 5e-3), ("Q8_0", 5e-2)],
)
def test_gguf_formats_match_pytorch_reference(
    tmp_path: Path, spec: SyntheticModelSpec, gguf_dtype: str, atol: float
) -> None:
    ref_logits = pytorch_reference_forward(spec.config, spec.weights, PROMPT_IDS)
    gguf_path = write_gguf_model(tmp_path / f"{spec.name}_{gguf_dtype}.gguf", spec, dtype=gguf_dtype)

    with AurelEngine(gguf_path, backend="auto") as eng:
        assert eng.config.architecture == (
            "qwen" if spec.config["model_type"].startswith("qwen") else spec.config["model_type"]
        )
        logits = eng.forward_logits(PROMPT_IDS).to_numpy()
        np.testing.assert_allclose(logits, ref_logits, atol=atol)

        # Verify embedded GGUF tokenizer works for text generation
        res = eng.generate(
            "hello world",
            GenerationConfig(max_new_tokens=4, temperature=0.0, ignore_eos=True),
        )
        assert res.generated_tokens == 4
