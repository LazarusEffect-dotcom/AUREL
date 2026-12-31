"""Deterministic synthetic model factory and pure-PyTorch reference forward pass.

Creates valid Safetensors, PyTorch `.pt`, and GGUF v3 artifacts (with matching
`config.json` and `tokenizer.json`) for Charlatan, Llama, and Qwen variants,
alongside an independent PyTorch reference forward pass for numerical validation.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30


@dataclass
class SyntheticModelSpec:
    name: str
    config: dict[str, Any]
    weights: dict[str, np.ndarray]
    vocab: list[str]
    gguf_arch: str


def build_default_vocab(vocab_size: int = 64) -> list[str]:
    base = [
        "<pad>",
        "<s>",
        "</s>",
        "hello",
        "world",
        "aurel",
        "engine",
        "token",
        "test",
        "prompt",
        "user:",
        "assistant:",
        "system:",
        "the",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "lazy",
        "dog",
        "model",
        "inference",
        "native",
        "fast",
        "safe",
    ]
    vocab = list(base[:vocab_size])
    while len(vocab) < vocab_size:
        vocab.append(f"tok{len(vocab)}")
    return vocab


def _rand_weight(rng: np.random.Generator, shape: tuple[int, ...], std: float = 0.08) -> np.ndarray:
    return rng.normal(loc=0.0, scale=std, size=shape).astype(np.float32)


def _build_decoder_weights(cfg: dict[str, Any], seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    vocab = int(cfg["vocab_size"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    attn_bias = bool(cfg.get("attention_bias", False))
    qk_norm = bool(cfg.get("qk_norm", False))
    tied = bool(cfg.get("tie_word_embeddings", False))

    weights: dict[str, np.ndarray] = {}
    weights["model.embed_tokens.weight"] = _rand_weight(rng, (vocab, hidden), std=0.12)

    for i in range(n_layers):
        p = f"model.layers.{i}."
        weights[p + "input_layernorm.weight"] = (
            1.0 + rng.normal(0.0, 0.05, size=(hidden,))
        ).astype(np.float32)
        weights[p + "self_attn.q_proj.weight"] = _rand_weight(rng, (q_dim, hidden))
        weights[p + "self_attn.k_proj.weight"] = _rand_weight(rng, (kv_dim, hidden))
        weights[p + "self_attn.v_proj.weight"] = _rand_weight(rng, (kv_dim, hidden))
        weights[p + "self_attn.o_proj.weight"] = _rand_weight(rng, (hidden, q_dim))

        if attn_bias:
            weights[p + "self_attn.q_proj.bias"] = _rand_weight(rng, (q_dim,), std=0.04)
            weights[p + "self_attn.k_proj.bias"] = _rand_weight(rng, (kv_dim,), std=0.04)
            weights[p + "self_attn.v_proj.bias"] = _rand_weight(rng, (kv_dim,), std=0.04)

        if qk_norm:
            weights[p + "self_attn.q_norm.weight"] = (
                1.0 + rng.normal(0.0, 0.05, size=(head_dim,))
            ).astype(np.float32)
            weights[p + "self_attn.k_norm.weight"] = (
                1.0 + rng.normal(0.0, 0.05, size=(head_dim,))
            ).astype(np.float32)

        weights[p + "post_attention_layernorm.weight"] = (
            1.0 + rng.normal(0.0, 0.05, size=(hidden,))
        ).astype(np.float32)
        weights[p + "mlp.gate_proj.weight"] = _rand_weight(rng, (inter, hidden))
        weights[p + "mlp.up_proj.weight"] = _rand_weight(rng, (inter, hidden))
        weights[p + "mlp.down_proj.weight"] = _rand_weight(rng, (hidden, inter))

    weights["model.norm.weight"] = (
        1.0 + rng.normal(0.0, 0.05, size=(hidden,))
    ).astype(np.float32)

    if not tied:
        weights["lm_head.weight"] = _rand_weight(rng, (vocab, hidden), std=0.12)

    return weights


def build_charlatan_v1_spec(seed: int = 101) -> SyntheticModelSpec:
    """Charlatan v1: RMSNorm, MHA, SwiGLU, untied lm_head."""
    cfg = {
        "model_type": "charlatan",
        "architectures": ["CharlatanForCausalLM"],
        "variant_tag": "charlatan-v1",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_interleaved": False,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_output_bias": False,
        "qk_norm": False,
        "use_layernorm": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    return SyntheticModelSpec(
        name="charlatan_v1",
        config=cfg,
        weights=_build_decoder_weights(cfg, seed),
        vocab=build_default_vocab(64),
        gguf_arch="charlatan",
    )


def build_charlatan_v2_spec(seed: int = 102) -> SyntheticModelSpec:
    """Charlatan v2: RMSNorm, GQA, QK-norm, SwiGLU, tied lm_head."""
    cfg = {
        "model_type": "charlatan",
        "architectures": ["CharlatanForCausalLM"],
        "variant_tag": "charlatan-v2",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50000.0,
        "rope_interleaved": False,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "attention_output_bias": False,
        "qk_norm": True,
        "use_layernorm": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    return SyntheticModelSpec(
        name="charlatan_v2",
        config=cfg,
        weights=_build_decoder_weights(cfg, seed),
        vocab=build_default_vocab(64),
        gguf_arch="charlatan",
    )


def build_llama2_spec(seed: int = 201) -> SyntheticModelSpec:
    """Llama-2 style: MHA, RoPE theta=10000, untied lm_head."""
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "variant_tag": "llama-2",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    return SyntheticModelSpec(
        name="llama2_mha",
        config=cfg,
        weights=_build_decoder_weights(cfg, seed),
        vocab=build_default_vocab(64),
        gguf_arch="llama",
    )


def build_llama3_spec(seed: int = 202) -> SyntheticModelSpec:
    """Llama-3 style: GQA, RoPE theta=500000, tied lm_head."""
    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "variant_tag": "llama-3",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": True,
        "attention_bias": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    return SyntheticModelSpec(
        name="llama3_gqa",
        config=cfg,
        weights=_build_decoder_weights(cfg, seed),
        vocab=build_default_vocab(64),
        gguf_arch="llama",
    )


def build_qwen2_spec(seed: int = 301) -> SyntheticModelSpec:
    """Qwen2 style: GQA, REQUIRED QKV bias, theta=1000000, untied."""
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "variant_tag": "qwen2",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "attention_bias": True,
        "attention_output_bias": False,
        "qk_norm": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    return SyntheticModelSpec(
        name="qwen2_untied",
        config=cfg,
        weights=_build_decoder_weights(cfg, seed),
        vocab=build_default_vocab(64),
        gguf_arch="qwen2",
    )


def build_qwen2_5_spec(seed: int = 302) -> SyntheticModelSpec:
    """Qwen2.5 style: GQA, REQUIRED QKV bias, theta=1000000, tied."""
    cfg = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "variant_tag": "qwen2_5",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "attention_bias": True,
        "attention_output_bias": False,
        "qk_norm": False,
        "hidden_act": "silu",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    return SyntheticModelSpec(
        name="qwen2_5_tied",
        config=cfg,
        weights=_build_decoder_weights(cfg, seed),
        vocab=build_default_vocab(64),
        gguf_arch="qwen2",
    )


def all_architecture_specs() -> list[SyntheticModelSpec]:
    return [
        build_charlatan_v1_spec(),
        build_charlatan_v2_spec(),
        build_llama2_spec(),
        build_llama3_spec(),
        build_qwen2_spec(),
        build_qwen2_5_spec(),
    ]


# -----------------------------------------------------------------------------
# Artifact Writers (Tokenizer, Safetensors, PyTorch .pt, GGUF v3)
# -----------------------------------------------------------------------------
def write_tokenizer_json(
    path: Path,
    vocab: list[str],
    bos_id: int = 1,
    eos_id: int = 2,
    pad_id: int = 0,
) -> Path:
    vocab_map = {tok: idx for idx, tok in enumerate(vocab)}
    added = []
    for idx, tok in ((pad_id, vocab[pad_id]), (bos_id, vocab[bos_id]), (eos_id, vocab[eos_id])):
        added.append({"id": idx, "content": tok, "special": True})
    payload = {
        "version": "1.0",
        "added_tokens": added,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {
            "type": "WordLevel",
            "vocab": vocab_map,
            "unk_token": vocab[pad_id],
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _tensor_to_safetensors_bytes(arr: np.ndarray, dtype: str) -> tuple[str, bytes]:
    dt = dtype.upper()
    if dt in ("FP32", "F32"):
        return "F32", np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    if dt in ("FP16", "F16"):
        return "F16", np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    if dt == "BF16":
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(torch.bfloat16)
        return "BF16", t.contiguous().view(torch.uint8).numpy().tobytes()
    raise ValueError(f"Unsupported safetensors writer dtype: {dtype}")


def write_safetensors_model(
    output_dir: Path,
    spec: SyntheticModelSpec,
    dtype: str = "FP32",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(spec.config, indent=2) + "\n", encoding="utf-8"
    )
    write_tokenizer_json(
        output_dir / "tokenizer.json",
        spec.vocab,
        bos_id=int(spec.config["bos_token_id"]),
        eos_id=int(spec.config["eos_token_id"]),
        pad_id=int(spec.config["pad_token_id"]),
    )

    header: dict[str, Any] = {
        "__metadata__": {
            "format": "pt",
            "aurel.synthetic": spec.name,
            "aurel.dtype": dtype,
        }
    }
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(spec.weights.keys()):
        arr = spec.weights[name]
        st_dtype, raw = _tensor_to_safetensors_bytes(arr, dtype)
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(header_bytes)) % 8
    if pad_len:
        header_bytes += b" " * pad_len
    st_path = output_dir / "model.safetensors"
    with st_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in chunks:
            f.write(c)
    return output_dir


def write_pytorch_checkpoint(
    output_dir: Path,
    spec: SyntheticModelSpec,
    wrapped: bool = False,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = output_dir / "config.json"
    cfg_path.write_text(json.dumps(spec.config, indent=2) + "\n", encoding="utf-8")
    write_tokenizer_json(
        output_dir / "tokenizer.json",
        spec.vocab,
        bos_id=int(spec.config["bos_token_id"]),
        eos_id=int(spec.config["eos_token_id"]),
        pad_id=int(spec.config["pad_token_id"]),
    )
    state = {k: torch.from_numpy(v.copy()) for k, v in spec.weights.items()}
    payload: Any = {"state_dict": state, "epoch": 1} if wrapped else state
    pt_path = output_dir / "checkpoint.pt"
    torch.save(payload, str(pt_path))
    return pt_path, cfg_path


def _hf_name_to_gguf(name: str) -> str:
    if name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if name == "model.norm.weight":
        return "output_norm.weight"
    if name == "lm_head.weight":
        return "output.weight"
    if name.startswith("model.layers."):
        rest = name[len("model.layers.") :]
        layer_idx, suffix = rest.split(".", 1)
        mapping = {
            "input_layernorm.weight": "attn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.q_proj.bias": "attn_q.bias",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.k_proj.bias": "attn_k.bias",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.v_proj.bias": "attn_v.bias",
            "self_attn.o_proj.weight": "attn_output.weight",
            "self_attn.o_proj.bias": "attn_output.bias",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
        }
        return f"blk.{layer_idx}.{mapping[suffix]}"
    raise KeyError(f"Unmapped HF weight name for GGUF: {name}")


def _pack_q8_0(arr: np.ndarray) -> bytes:
    """Pack a contiguous FP32 array whose innermost dim is a multiple of 32 into GGUF Q8_0."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for block in flat:
        amax = float(np.max(np.abs(block)))
        scale = np.float16(amax / 127.0) if amax > 0.0 else np.float16(0.0)
        scale_f32 = float(scale)
        if scale_f32 == 0.0:
            quants = np.zeros(32, dtype=np.int8)
        else:
            quants = np.clip(np.round(block / scale_f32), -127, 127).astype(np.int8)
        out.extend(scale.tobytes())
        out.extend(quants.tobytes())
    return bytes(out)


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_gguf_model(
    output_path: Path,
    spec: SyntheticModelSpec,
    dtype: str = "F32",
) -> Path:
    """Write a compliant GGUF v3 file with embedded metadata, vocab, and aligned tensor payloads."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = spec.config
    arch = spec.gguf_arch

    meta_entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _gguf_str(arch)),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", GGUF_ALIGNMENT)),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["max_position_embeddings"]))),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["hidden_size"]))),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["num_hidden_layers"]))),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["intermediate_size"]))),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["num_attention_heads"]))),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["num_key_value_heads"]))),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["head_dim"]))),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, struct.pack("<f", float(cfg["rms_norm_eps"]))),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, struct.pack("<f", float(cfg["rope_theta"]))),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["vocab_size"]))),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["bos_token_id"]))),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["eos_token_id"]))),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, struct.pack("<I", int(cfg["pad_token_id"]))),
    ]

    # Embed tokenizer.ggml.tokens array
    tok_arr = bytearray(struct.pack("<IQ", GGUF_TYPE_STRING, len(spec.vocab)))
    for t in spec.vocab:
        tok_arr.extend(_gguf_str(t))
    meta_entries.append(("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, bytes(tok_arr)))

    # Prepare tensor payloads (keep 1D norm/bias tensors as F32 when quantizing to Q8_0)
    tensor_records: list[tuple[str, tuple[int, ...], int, int, bytes]] = []
    rel_offset = 0
    dt_upper = dtype.upper()
    for hf_name in sorted(spec.weights.keys()):
        arr = np.ascontiguousarray(spec.weights[hf_name], dtype=np.float32)
        gname = _hf_name_to_gguf(hf_name)
        if dt_upper == "Q8_0" and arr.ndim == 2 and arr.shape[-1] % 32 == 0:
            ggml_type = GGML_TYPE_Q8_0
            raw = _pack_q8_0(arr)
        elif dt_upper in ("F16", "FP16") and arr.ndim == 2:
            ggml_type = GGML_TYPE_F16
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        else:
            ggml_type = GGML_TYPE_F32
            raw = arr.tobytes()

        # Align each tensor relative offset to GGUF_ALIGNMENT
        pad = (-rel_offset) % GGUF_ALIGNMENT
        rel_offset += pad
        tensor_records.append((gname, arr.shape, ggml_type, rel_offset, raw))
        rel_offset += len(raw)

    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensor_records), len(meta_entries)))

    for key, vtype, payload in meta_entries:
        buf.extend(_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(payload)

    for gname, shape, ggml_type, t_off, _ in tensor_records:
        buf.extend(_gguf_str(gname))
        buf.extend(struct.pack("<I", len(shape)))
        # GGUF stores dimensions in reversed order (ne[0] = innermost contiguous dim)
        for dim in reversed(shape):
            buf.extend(struct.pack("<Q", int(dim)))
        buf.extend(struct.pack("<IQ", ggml_type, t_off))

    header_pad = (-len(buf)) % GGUF_ALIGNMENT
    buf.extend(b"\x00" * header_pad)
    data_start = len(buf)

    for _, _, _, t_off, raw in tensor_records:
        target_pos = data_start + t_off
        if len(buf) < target_pos:
            buf.extend(b"\x00" * (target_pos - len(buf)))
        buf.extend(raw)

    output_path.write_bytes(bytes(buf))
    return output_path


# -----------------------------------------------------------------------------
# Independent Pure-PyTorch Reference Forward Pass
# -----------------------------------------------------------------------------
def _torch_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def _torch_rope(
    x: torch.Tensor,
    position_offset: int,
    theta: float,
    interleaved: bool = False,
) -> torch.Tensor:
    # x: [seq_len, num_heads, head_dim]
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    k = torch.arange(half, dtype=torch.float64)
    inv_freq = 1.0 / (float(theta) ** (2.0 * k / float(head_dim)))
    positions = torch.arange(position_offset, position_offset + seq_len, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)  # [seq_len, half]
    cos = torch.cos(angles).unsqueeze(1)  # [seq_len, 1, half]
    sin = torch.sin(angles).unsqueeze(1)

    xd = x.to(torch.float64)
    if not interleaved:
        x0 = xd[..., :half]
        x1 = xd[..., half:]
        out0 = x0 * cos - x1 * sin
        out1 = x0 * sin + x1 * cos
        return torch.cat([out0, out1], dim=-1).to(torch.float32)
    x0 = xd[..., 0::2]
    x1 = xd[..., 1::2]
    out = torch.empty_like(xd)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x0 * sin + x1 * cos
    return out.to(torch.float32)


@torch.no_grad()
def pytorch_reference_forward(
    config: dict[str, Any],
    weights: dict[str, np.ndarray],
    token_ids: Sequence[int],
) -> np.ndarray:
    """Independent pure-PyTorch FP32 reference forward pass for decoder models."""
    tw = {k: torch.from_numpy(v.astype(np.float32, copy=True)) for k, v in weights.items()}
    ids = torch.tensor(list(token_ids), dtype=torch.long)
    seq_len = len(token_ids)

    hidden = F.embedding(ids, tw["model.embed_tokens.weight"])
    n_layers = int(config["num_hidden_layers"])
    n_heads = int(config["num_attention_heads"])
    n_kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config["head_dim"])
    eps = float(config["rms_norm_eps"])
    rope_theta = float(config["rope_theta"])
    rope_interleaved = bool(config.get("rope_interleaved", False))
    use_layernorm = bool(config.get("use_layernorm", False))
    attn_bias = bool(config.get("attention_bias", False))
    qk_norm = bool(config.get("qk_norm", False))
    use_gelu = str(config.get("hidden_act", "silu")).lower() == "gelu"
    repeat_factor = n_heads // n_kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    causal_mask = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32), diagonal=1
    )

    for i in range(n_layers):
        p = f"model.layers.{i}."
        if use_layernorm:
            normed = F.layer_norm(
                hidden, (hidden.shape[-1],), tw[p + "input_layernorm.weight"], None, eps
            )
        else:
            normed = _torch_rmsnorm(hidden, tw[p + "input_layernorm.weight"], eps)

        q = F.linear(
            normed,
            tw[p + "self_attn.q_proj.weight"],
            tw[p + "self_attn.q_proj.bias"] if attn_bias else None,
        ).view(seq_len, n_heads, head_dim)
        k = F.linear(
            normed,
            tw[p + "self_attn.k_proj.weight"],
            tw[p + "self_attn.k_proj.bias"] if attn_bias else None,
        ).view(seq_len, n_kv_heads, head_dim)
        v = F.linear(
            normed,
            tw[p + "self_attn.v_proj.weight"],
            tw[p + "self_attn.v_proj.bias"] if attn_bias else None,
        ).view(seq_len, n_kv_heads, head_dim)

        if qk_norm:
            q = _torch_rmsnorm(q, tw[p + "self_attn.q_norm.weight"], eps)
            k = _torch_rmsnorm(k, tw[p + "self_attn.k_norm.weight"], eps)

        q = _torch_rope(q, 0, rope_theta, rope_interleaved)
        k = _torch_rope(k, 0, rope_theta, rope_interleaved)

        if repeat_factor > 1:
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        # [n_heads, seq_len, head_dim]
        qh = q.transpose(0, 1)
        kh = k.transpose(0, 1)
        vh = v.transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale + causal_mask.unsqueeze(0)
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, vh).transpose(0, 1).contiguous().view(seq_len, n_heads * head_dim)
        hidden = hidden + F.linear(attn_out, tw[p + "self_attn.o_proj.weight"])

        if use_layernorm:
            normed_mlp = F.layer_norm(
                hidden, (hidden.shape[-1],), tw[p + "post_attention_layernorm.weight"], None, eps
            )
        else:
            normed_mlp = _torch_rmsnorm(hidden, tw[p + "post_attention_layernorm.weight"], eps)

        gate = F.linear(normed_mlp, tw[p + "mlp.gate_proj.weight"])
        up = F.linear(normed_mlp, tw[p + "mlp.up_proj.weight"])
        act = (F.gelu(gate, approximate="none") if use_gelu else F.silu(gate)) * up
        hidden = hidden + F.linear(act, tw[p + "mlp.down_proj.weight"])

    if use_layernorm:
        hidden = F.layer_norm(hidden, (hidden.shape[-1],), tw["model.norm.weight"], None, eps)
    else:
        hidden = _torch_rmsnorm(hidden, tw["model.norm.weight"], eps)

    lm_w = tw["lm_head.weight"] if "lm_head.weight" in tw else tw["model.embed_tokens.weight"]
    logits = F.linear(hidden, lm_w)
    return logits.numpy()


def pytorch_reference_greedy_generate(
    config: dict[str, Any],
    weights: dict[str, np.ndarray],
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    ignore_eos: bool = True,
) -> list[int]:
    seq = list(prompt_ids)
    generated: list[int] = []
    eos_id = int(config["eos_token_id"])
    for _ in range(max_new_tokens):
        logits = pytorch_reference_forward(config, weights, seq)
        next_tok = int(np.argmax(logits[-1]))
        if not ignore_eos and next_tok == eos_id:
            break
        generated.append(next_tok)
        seq.append(next_tok)
    return generated
