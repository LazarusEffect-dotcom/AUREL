"""Unit reference verification of EVERY native AUREL operator and quantization dtype.

Validates CpuScalar and CpuAvx2 directly against independent NumPy & PyTorch
reference calculations within documented per-operator tolerances (see docs/tolerances.md).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from aurel import (
    AurelError,
    BackendType,
    DType,
    Tensor,
    detect_capabilities,
    is_backend_available,
    ops,
    quant,
)


def _available_cpu_backends() -> list[BackendType]:
    backends = [BackendType.CpuScalar]
    if is_backend_available(BackendType.CpuAvx2):
        backends.append(BackendType.CpuAvx2)
    return backends


BACKENDS = _available_cpu_backends()


@pytest.mark.parametrize("backend", BACKENDS)
def test_elementwise_ops_vs_numpy(backend: BackendType) -> None:
    rng = np.random.default_rng(1)
    a_np = rng.uniform(-2.0, 2.0, size=(4, 17)).astype(np.float32)
    b_np = rng.uniform(0.5, 2.5, size=(4, 17)).astype(np.float32)

    a = Tensor.from_numpy(a_np)
    b = Tensor.from_numpy(b_np)

    np.testing.assert_allclose(ops.add(a, b, backend).to_numpy(), a_np + b_np, atol=1e-6)
    np.testing.assert_allclose(ops.sub(a, b, backend).to_numpy(), a_np - b_np, atol=1e-6)
    np.testing.assert_allclose(ops.mul(a, b, backend).to_numpy(), a_np * b_np, atol=1e-6)
    np.testing.assert_allclose(ops.div(a, b, backend).to_numpy(), a_np / b_np, atol=1e-5)
    np.testing.assert_allclose(ops.scale(a, -1.75, backend).to_numpy(), a_np * -1.75, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_matmul_and_transpose_vs_pytorch(backend: BackendType) -> None:
    rng = np.random.default_rng(2)
    a_np = rng.normal(0.0, 0.5, size=(13, 35)).astype(np.float32)
    b_np = rng.normal(0.0, 0.5, size=(35, 19)).astype(np.float32)

    out = ops.matmul(Tensor.from_numpy(a_np), Tensor.from_numpy(b_np), backend).to_numpy()
    ref = (torch.from_numpy(a_np) @ torch.from_numpy(b_np)).numpy()
    np.testing.assert_allclose(out, ref, atol=1e-4, rtol=1e-4)

    # Batched 3D matmul
    ba = rng.normal(0.0, 0.5, size=(3, 7, 16)).astype(np.float32)
    bb = rng.normal(0.0, 0.5, size=(3, 16, 11)).astype(np.float32)
    bout = ops.matmul(Tensor.from_numpy(ba), Tensor.from_numpy(bb), backend).to_numpy()
    bref = torch.matmul(torch.from_numpy(ba), torch.from_numpy(bb)).numpy()
    np.testing.assert_allclose(bout, bref, atol=1e-4, rtol=1e-4)

    # 2D transpose
    tr = ops.transpose_2d(Tensor.from_numpy(a_np), backend).to_numpy()
    np.testing.assert_allclose(tr, a_np.T, atol=0.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_fp32_fp16_bf16_vs_pytorch(backend: BackendType) -> None:
    rng = np.random.default_rng(3)
    x_np = rng.normal(0.0, 0.5, size=(5, 32)).astype(np.float32)
    w_np = rng.normal(0.0, 0.25, size=(19, 32)).astype(np.float32)
    bias_np = rng.normal(0.0, 0.1, size=(19,)).astype(np.float32)

    x = Tensor.from_numpy(x_np)
    w = Tensor.from_numpy(w_np)
    bias = Tensor.from_numpy(bias_np)

    ref = F.linear(torch.from_numpy(x_np), torch.from_numpy(w_np), torch.from_numpy(bias_np)).numpy()
    np.testing.assert_allclose(ops.linear(x, w, bias, backend).to_numpy(), ref, atol=1e-4)

    # FP16 weight linear
    w_fp16 = w.to_dtype(DType.FP16)
    out_fp16 = ops.linear(x, w_fp16, bias, backend).to_numpy()
    np.testing.assert_allclose(out_fp16, ref, atol=5e-3)

    # BF16 weight linear
    w_bf16 = w.to_dtype(DType.BF16)
    out_bf16 = ops.linear(x, w_bf16, bias, backend).to_numpy()
    np.testing.assert_allclose(out_bf16, ref, atol=2e-2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_softmax_silu_gelu_swiglu_vs_pytorch(backend: BackendType) -> None:
    rng = np.random.default_rng(4)
    x_np = rng.normal(0.0, 2.0, size=(4, 23)).astype(np.float32)
    up_np = rng.normal(0.0, 1.0, size=(4, 23)).astype(np.float32)
    xt = torch.from_numpy(x_np)
    upt = torch.from_numpy(up_np)

    x = Tensor.from_numpy(x_np)
    up = Tensor.from_numpy(up_np)

    np.testing.assert_allclose(
        ops.softmax(x, -1, backend).to_numpy(), F.softmax(xt, dim=-1).numpy(), atol=1e-5
    )
    np.testing.assert_allclose(
        ops.softmax(x, 0, backend).to_numpy(), F.softmax(xt, dim=0).numpy(), atol=1e-5
    )
    # Extreme values numerical stability check
    extreme = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]], dtype=np.float32)
    sm_ext = ops.softmax(Tensor.from_numpy(extreme), -1, backend).to_numpy()
    assert np.all(np.isfinite(sm_ext))
    np.testing.assert_allclose(
        sm_ext, F.softmax(torch.from_numpy(extreme), dim=-1).numpy(), atol=1e-5
    )

    np.testing.assert_allclose(ops.silu(x, backend).to_numpy(), F.silu(xt).numpy(), atol=1e-5)
    np.testing.assert_allclose(
        ops.gelu(x, backend).to_numpy(), F.gelu(xt, approximate="none").numpy(), atol=1e-5
    )
    np.testing.assert_allclose(
        ops.swiglu(x, up, backend).to_numpy(), (F.silu(xt) * upt).numpy(), atol=1e-5
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_rmsnorm_and_layernorm_vs_pytorch(backend: BackendType) -> None:
    rng = np.random.default_rng(5)
    x_np = rng.normal(0.0, 1.5, size=(3, 7, 32)).astype(np.float32)
    w_np = rng.uniform(0.5, 1.5, size=(32,)).astype(np.float32)
    b_np = rng.normal(0.0, 0.2, size=(32,)).astype(np.float32)

    xt = torch.from_numpy(x_np)
    wt = torch.from_numpy(w_np)
    bt = torch.from_numpy(b_np)

    eps = 1e-6
    rms_ref = (xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + eps) * wt).numpy()
    rms_out = ops.rmsnorm(Tensor.from_numpy(x_np), Tensor.from_numpy(w_np), eps, backend).to_numpy()
    np.testing.assert_allclose(rms_out, rms_ref, atol=1e-5)

    ln_ref = F.layer_norm(xt, (32,), wt, bt, eps=1e-5).numpy()
    ln_out = ops.layernorm(
        Tensor.from_numpy(x_np), Tensor.from_numpy(w_np), Tensor.from_numpy(b_np), 1e-5, backend
    ).to_numpy()
    np.testing.assert_allclose(ln_out, ln_ref, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("interleaved", [False, True])
def test_rope_vs_pytorch(backend: BackendType, interleaved: bool) -> None:
    from tests.integration.model_factory import _torch_rope

    rng = np.random.default_rng(6)
    x_np = rng.normal(0.0, 1.0, size=(9, 4, 16)).astype(np.float32)
    ref = _torch_rope(torch.from_numpy(x_np), 5, 500000.0, interleaved=interleaved).numpy()
    out = ops.rope(Tensor.from_numpy(x_np), 5, 500000.0, interleaved, backend).to_numpy()
    np.testing.assert_allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_embedding_vs_pytorch(backend: BackendType) -> None:
    rng = np.random.default_rng(7)
    w_np = rng.normal(0.0, 0.5, size=(32, 16)).astype(np.float32)
    idx_list = [0, 5, 31, 2, 17]

    ref = F.embedding(torch.tensor(idx_list, dtype=torch.long), torch.from_numpy(w_np)).numpy()
    out64 = ops.embedding(
        Tensor.from_int64_list([len(idx_list)], idx_list), Tensor.from_numpy(w_np), backend
    ).to_numpy()
    out32 = ops.embedding(
        Tensor.from_int32_list([len(idx_list)], idx_list), Tensor.from_numpy(w_np), backend
    ).to_numpy()
    np.testing.assert_allclose(out64, ref, atol=1e-6)
    np.testing.assert_allclose(out32, ref, atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("num_kv_heads", [4, 2])
def test_attention_naive_and_tiled_vs_pytorch(
    backend: BackendType, causal: bool, num_kv_heads: int
) -> None:
    rng = np.random.default_rng(8)
    q_len, kv_len, num_heads, head_dim = 11, 15, 4, 16
    q_np = rng.normal(0.0, 0.4, size=(q_len, num_heads, head_dim)).astype(np.float32)
    k_np = rng.normal(0.0, 0.4, size=(kv_len, num_kv_heads, head_dim)).astype(np.float32)
    v_np = rng.normal(0.0, 0.4, size=(kv_len, num_kv_heads, head_dim)).astype(np.float32)

    q_t = torch.from_numpy(q_np)
    k_t = torch.from_numpy(k_np).repeat_interleave(num_heads // num_kv_heads, dim=1)
    v_t = torch.from_numpy(v_np).repeat_interleave(num_heads // num_kv_heads, dim=1)

    scores = torch.matmul(q_t.transpose(0, 1), k_t.transpose(0, 1).transpose(-2, -1)) / math.sqrt(
        head_dim
    )
    if causal:
        offset = kv_len - q_len
        mask = torch.zeros((q_len, kv_len), dtype=torch.float32)
        for i in range(q_len):
            for j in range(kv_len):
                if j > offset + i:
                    mask[i, j] = float("-inf")
        scores = scores + mask.unsqueeze(0)
    ref = torch.matmul(F.softmax(scores, dim=-1), v_t.transpose(0, 1)).transpose(0, 1).numpy()

    qt, kt, vt = Tensor.from_numpy(q_np), Tensor.from_numpy(k_np), Tensor.from_numpy(v_np)
    naive = ops.attention_naive(qt, kt, vt, causal=causal, backend=backend).to_numpy()
    tiled = ops.attention_tiled(qt, kt, vt, causal=causal, block_size=4, backend=backend).to_numpy()

    np.testing.assert_allclose(naive, ref, atol=1e-4)
    np.testing.assert_allclose(tiled, ref, atol=1e-4)
    np.testing.assert_allclose(tiled, naive, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_quantization_formats_and_linear_vs_reference(backend: BackendType) -> None:
    rng = np.random.default_rng(9)
    x_np = rng.normal(0.0, 0.4, size=(4, 64)).astype(np.float32)
    w_np = rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32)
    b_np = rng.normal(0.0, 0.05, size=(32,)).astype(np.float32)

    ref_linear = F.linear(
        torch.from_numpy(x_np), torch.from_numpy(w_np), torch.from_numpy(b_np)
    ).numpy()
    x = Tensor.from_numpy(x_np)
    w = Tensor.from_numpy(w_np)
    b = Tensor.from_numpy(b_np)

    # FP16 & BF16 round-trip
    np.testing.assert_allclose(w.to_dtype(DType.FP16).to_numpy(), w_np, atol=1e-3)
    np.testing.assert_allclose(w.to_dtype(DType.BF16).to_numpy(), w_np, atol=1e-2)

    # Q8_0 round-trip + quantized_linear
    wq8 = quant.quantize_q8_0(w)
    assert wq8.dtype == DType.Q8_0
    np.testing.assert_allclose(quant.dequantize_q8_0(wq8).to_numpy(), w_np, atol=1e-2)
    out_q8 = quant.quantized_linear(x, wq8, b, backend).to_numpy()
    np.testing.assert_allclose(out_q8, ref_linear, atol=5e-2)

    # Q4_0 round-trip + quantized_linear
    wq4 = quant.quantize_q4_0(w)
    assert wq4.dtype == DType.Q4_0
    np.testing.assert_allclose(quant.dequantize_q4_0(wq4).to_numpy(), w_np, atol=1.5e-1)
    out_q4 = quant.quantized_linear(x, wq4, b, backend).to_numpy()
    np.testing.assert_allclose(out_q4, ref_linear, atol=2.5e-1)

    # Per-row INT8
    wi8, si8 = quant.quantize_int8_per_row(w)
    assert wi8.dtype == DType.INT8
    np.testing.assert_allclose(quant.dequantize_int8_per_row(wi8, si8).to_numpy(), w_np, atol=1e-2)
    out_i8 = quant.quantized_linear_per_row(x, wi8, si8, b, backend).to_numpy()
    np.testing.assert_allclose(out_i8, ref_linear, atol=5e-2)

    # Per-row INT4
    wi4, si4 = quant.quantize_int4_per_row(w)
    assert wi4.dtype == DType.INT4
    np.testing.assert_allclose(quant.dequantize_int4_per_row(wi4, si4).to_numpy(), w_np, atol=1.5e-1)
    out_i4 = quant.quantized_linear_per_row(x, wi4, si4, b, backend).to_numpy()
    np.testing.assert_allclose(out_i4, ref_linear, atol=2.5e-1)


def test_python_native_boundary_validation() -> None:
    caps = detect_capabilities()
    assert caps.cpu_scalar is True

    with pytest.raises(AurelError):
        Tensor.zeros([-1, 4])
    t = Tensor.from_list([2, 2], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(AurelError):
        t.at(-1)
    with pytest.raises(AurelError):
        t.at2d(0, -1)
    with pytest.raises(AurelError):
        ops.scale(t, float("nan"))
    with pytest.raises(AurelError):
        ops.rmsnorm(t, Tensor.from_list([2], [1.0, 1.0]), eps=0.0)
    with pytest.raises(AurelError):
        ops.rmsnorm(t, Tensor.from_list([2], [1.0, 1.0]), eps=float("inf"))
    with pytest.raises(AurelError):
        ops.rope(Tensor.zeros([2, 2, 4]), position_offset=-1)
    with pytest.raises(AurelError):
        ops.attention_tiled(
            Tensor.zeros([2, 2, 4]), Tensor.zeros([2, 2, 4]), Tensor.zeros([2, 2, 4]), block_size=0
        )


def test_strict_int_validation_rejects_bool_and_float() -> None:
    from aurel import GenerationConfig

    # Tensor shape/index/op parameters reject float and bool with TypeError
    with pytest.raises(TypeError):
        Tensor.zeros([2.9])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Tensor.zeros([True])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Tensor.empty([2.5])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Tensor.from_list([2.5], [1.0, 2.0])  # type: ignore[list-item]

    t = Tensor.from_list([2, 2], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(TypeError):
        t.at(-0.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        t.at(True)
    with pytest.raises(TypeError):
        t.at2d(0.5, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        t.view([4.0])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        t.reshape([4.0])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        t.slice(0, 0.5, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        t.transpose_view(False, 1)
    with pytest.raises(TypeError):
        ops.softmax(t, axis=-1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ops.rope(Tensor.zeros([2, 2, 4]), position_offset=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ops.attention_tiled(
            Tensor.zeros([2, 2, 4]),
            Tensor.zeros([2, 2, 4]),
            Tensor.zeros([2, 2, 4]),
            block_size=True,
        )

    # GenerationConfig integer fields reject float and bool with TypeError
    with pytest.raises(TypeError):
        GenerationConfig(stop_token_ids=[-0.5])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        GenerationConfig(max_new_tokens=True)
    with pytest.raises(TypeError):
        GenerationConfig(top_k=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GenerationConfig(seed=False)

    # AurelEngine, inspect_model, and ModelManager reject float and bool integer args with TypeError
    from pathlib import Path
    from aurel import AurelEngine, ModelManager, inspect_model

    eng = AurelEngine()
    with pytest.raises(TypeError):
        inspect_model("unused", context_length=True)
    with pytest.raises(TypeError):
        inspect_model("unused", context_length=2.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        eng.load("unused", max_context_length=1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        eng.load("unused", max_batch_size=True)
    with pytest.raises(TypeError):
        eng.decode([1.5])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        eng.forward_logits([True])
    with pytest.raises(TypeError):
        eng.generate_tokens([0.5])  # type: ignore[list-item]
    mgr = ModelManager(Path("."))
    with pytest.raises(TypeError):
        mgr.inspect("unused", context_length=True)
    with pytest.raises(TypeError):
        mgr.verify("unused", context_length=1.5)  # type: ignore[arg-type]


def test_deleting_native_error_attr_does_not_crash_translation() -> None:
    import gc
    import subprocess
    import sys
    from pathlib import Path

    from aurel._native_bridge import require_native

    native = require_native()
    saved_err_cls = native.AurelNativeError
    try:
        delattr(native, "AurelNativeError")
        gc.collect()
        with pytest.raises(saved_err_cls):
            native.Tensor.zeros([-1])
    finally:
        native.AurelNativeError = saved_err_cls

    # Isolated subprocess with zero Python-side references (no _native_bridge alias)
    ext_dir = str(Path(native.__file__).resolve().parent)
    code = (
        "import gc, os, sys\n"
        "if sys.platform == 'win32' and hasattr(os, 'add_dll_directory'):\n"
        f"    os.add_dll_directory({ext_dir!r})\n"
        "    for entry in os.environ.get('PATH', '').split(os.pathsep):\n"
        "        if entry and any(t in entry.lower() for t in ('mingw', 'ucrt64', 'msys', 'cuda')) and os.path.isdir(entry):\n"
        "            os.add_dll_directory(entry)\n"
        f"sys.path.insert(0, {ext_dir!r})\n"
        "import _aurel_native\n"
        "del _aurel_native.AurelNativeError\n"
        "gc.collect()\n"
        "try:\n"
        "    _aurel_native.Tensor.zeros([-1])\n"
        "except RuntimeError as e:\n"
        "    assert type(e).__name__ == 'AurelNativeError', type(e)\n"
        "    assert e.code_name == 'InvalidArgument', e.code_name\n"
        "else:\n"
        "    raise SystemExit(1)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
