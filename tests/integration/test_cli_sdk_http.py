"""End-to-end integration and security tests for all 3 AUREL interfaces:
1. CLI (`cli/aurel_cli.py` and native `aurel_cli` binary when built)
2. Python SDK (`AurelEngine`, `ModelManager`, streaming, batching)
3. Hardened HTTP API (FastAPI `TestClient`, OpenAI + P.A.A.T. endpoints, security controls)
"""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aurel import (
    AurelEngine,
    AurelError,
    GenerationConfig,
    ModelManager,
    SecurityPathError,
)
from aurel._native_bridge import require_native
from cli.aurel_cli import main as cli_main
from server.app import ServerSecurityConfig, create_app
from tests.integration.model_factory import (
    build_charlatan_v1_spec,
    write_pytorch_checkpoint,
    write_safetensors_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture(scope="module")
def sample_models_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("aurel_iface_models")
    spec = build_charlatan_v1_spec(seed=404)
    write_safetensors_model(base / "charlatan_tiny", spec, dtype="FP32")
    return base


# -----------------------------------------------------------------------------
# Interface 1: Python CLI & Native CLI
# -----------------------------------------------------------------------------
def test_python_cli_end_to_end(
    sample_models_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = sample_models_dir / "charlatan_tiny"

    # capabilities
    assert cli_main(["capabilities", "--json"]) == 0
    caps_json = json.loads(capsys.readouterr().out)
    assert caps_json["cpu_scalar"] is True

    # inspect
    assert cli_main(["inspect", str(model_dir), "--context", "32", "--json"]) == 0
    insp_json = json.loads(capsys.readouterr().out)
    assert insp_json["format"] == "safetensors"
    assert insp_json["config"]["architecture"] == "charlatan"
    assert insp_json["total_tensor_count"] > 0

    # run (non-streaming and streaming)
    assert (
        cli_main(
            [
                "run",
                str(model_dir),
                "--prompt",
                "hello world",
                "--max-tokens",
                "4",
                "--ignore-eos",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    assert (
        cli_main(
            [
                "run",
                str(model_dir),
                "--prompt",
                "hello world",
                "--max-tokens",
                "4",
                "--ignore-eos",
                "--stream",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # convert
    spec = build_charlatan_v1_spec(seed=405)
    pt_path, cfg_path = write_pytorch_checkpoint(tmp_path / "pt_in", spec)
    out_conv = tmp_path / "st_out"
    assert cli_main(["convert", str(pt_path), "--output", str(out_conv), "--config", str(cfg_path)]) == 0
    assert (out_conv / "model.safetensors").is_file()
    assert (out_conv / "config.json").is_file()
    _ = capsys.readouterr()

    # models list & verify
    assert cli_main(["models", "list", str(sample_models_dir), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert any(m["name"] == "charlatan_tiny" for m in listed)

    assert cli_main(["models", "verify", str(sample_models_dir), "charlatan_tiny", "--json"]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["valid"] is True

    # serve refuses non-loopback host without --allow-remote
    rc = cli_main(["serve", str(model_dir), "--host", "0.0.0.0"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "--allow-remote" in err


def test_native_cli_binary_if_built(sample_models_dir: Path) -> None:
    candidates = [
        REPO_ROOT / "build" / "aurel_cli.exe",
        REPO_ROOT / "build" / "Release" / "aurel_cli.exe",
        REPO_ROOT / "build" / "aurel_cli",
    ]
    binary = next((c for c in candidates if c.is_file()), None)
    if binary is None:
        pytest.skip("Native aurel_cli binary not built in build/")

    model_dir = sample_models_dir / "charlatan_tiny"
    res_cap = subprocess.run([str(binary), "capabilities"], capture_output=True, text=True, check=False)
    assert res_cap.returncode == 0
    assert "CPU Scalar" in res_cap.stdout

    res_insp = subprocess.run(
        [str(binary), "inspect", str(model_dir), "--context", "32"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_insp.returncode == 0
    assert "charlatan" in res_insp.stdout

    res_run = subprocess.run(
        [
            str(binary),
            "run",
            str(model_dir),
            "--prompt",
            "hello world",
            "--max-tokens",
            "4",
            "--ignore-eos",
            "--stream",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_run.returncode == 0
    assert "generated_tokens=4" in res_run.stderr


# -----------------------------------------------------------------------------
# Interface 2: Python SDK & ModelManager
# -----------------------------------------------------------------------------
def test_python_sdk_and_model_manager(sample_models_dir: Path) -> None:
    mgr = ModelManager(sample_models_dir)
    models = mgr.list_models()
    assert len(models) == 1
    assert models[0]["name"] == "charlatan_tiny"
    assert mgr.verify("charlatan_tiny")["valid"] is True

    # Path traversal protection
    for bad in ("../outside", "a/../../outside", "/etc/passwd", "C:\\Windows", "bad\x00name", ""):
        with pytest.raises(SecurityPathError):
            mgr.resolve_model_path(bad)

    model_dir = mgr.resolve_model_path("charlatan_tiny")
    with AurelEngine(model_dir, backend="auto", max_context_length=64) as engine:
        assert engine.is_loaded
        ids = engine.encode("hello world")
        assert len(ids) >= 2
        assert "hello" in engine.decode(ids)

        # Single generation
        cfg = GenerationConfig(max_new_tokens=5, temperature=0.0, ignore_eos=True)
        out = engine.generate("hello world", cfg)
        assert out.generated_tokens == 5

        # Stream generation + early cancellation
        chunks = list(engine.stream_generate("hello world", cfg))
        assert len(chunks) == 5
        assert [c.token_id for c in chunks] == out.generated_token_ids

        partial = []
        for chunk in engine.stream_generate("hello world", cfg):
            partial.append(chunk)
            if len(partial) == 2:
                break
        assert len(partial) == 2

        # Stream callback raising Python exception stops cleanly without crashing
        def _boom(_chunk):
            raise RuntimeError("stop-from-python")

        with pytest.raises(AurelError):
            engine.generate("hello world", cfg, stream_cb=_boom)

        # Batched generation
        batch_out = engine.generate_batch(["hello world", "aurel engine"], cfg)
        assert len(batch_out) == 2
        assert all(o.generated_tokens == 5 for o in batch_out)

    assert not engine.is_loaded


# -----------------------------------------------------------------------------
# Interface 3: Hardened FastAPI HTTP API
# -----------------------------------------------------------------------------
def test_http_api_endpoints_and_sse_streaming(sample_models_dir: Path) -> None:
    model_dir = sample_models_dir / "charlatan_tiny"
    with AurelEngine(model_dir, backend="auto", max_context_length=64) as engine:
        cfg = ServerSecurityConfig(
            models_dir=sample_models_dir,
            model_id="charlatan-tiny",
            max_batch_size=4,
            rate_limit_requests=100,
        )
        app = create_app(engine=engine, config=cfg)
        client = TestClient(app)

        # /health
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"
        assert r.json()["model_loaded"] is True

        # /v1/models
        r = client.get("/v1/models")
        assert r.status_code == 200
        assert r.json()["data"][0]["id"] == "charlatan-tiny"

        # /v1/completions (non-stream)
        r = client.post(
            "/v1/completions",
            json={"prompt": "hello world", "max_tokens": 4, "ignore_eos": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "text_completion"
        assert body["usage"]["completion_tokens"] == 4

        # /v1/completions (SSE streaming)
        with client.stream(
            "POST",
            "/v1/completions",
            json={"prompt": "hello world", "max_tokens": 4, "stream": True, "ignore_eos": True},
        ) as resp:
            assert resp.status_code == 200
            lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            assert len(lines) == 5  # 4 tokens + [DONE]

        # /v1/chat/completions (non-stream)
        r = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 4,
                "ignore_eos": True,
            },
        )
        assert r.status_code == 200
        assert r.json()["object"] == "chat.completion"

        # /v1/chat/completions (SSE streaming)
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 3,
                "stream": True,
                "ignore_eos": True,
            },
        ) as resp:
            assert resp.status_code == 200
            lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            assert len(lines) == 4

        # /api/v1/generate
        r = client.post(
            "/api/v1/generate",
            json={"prompt": "hello world", "max_tokens": 4, "ignore_eos": True},
        )
        assert r.status_code == 200
        assert r.json()["generated_tokens"] == 4

        # /api/v1/batch
        r = client.post(
            "/api/v1/batch",
            json={"prompts": ["hello world", "aurel test"], "max_tokens": 3, "ignore_eos": True},
        )
        assert r.status_code == 200
        assert r.json()["total_generated_tokens"] == 6

        # /api/v1/inspect (valid named model inside models_dir)
        r = client.post("/api/v1/inspect", json={"model_name": "charlatan_tiny"})
        assert r.status_code == 200
        assert r.json()["architecture"] == "charlatan"

        # /metrics
        r = client.get("/metrics")
        assert r.status_code == 200
        assert r.json()["requests_total"] >= 5
        assert r.json()["tokens_generated_total"] >= 15


def test_http_api_security_controls(sample_models_dir: Path) -> None:
    model_dir = sample_models_dir / "charlatan_tiny"

    # 1. Non-loopback host refused without allow_remote=True
    with pytest.raises(ValueError, match="allow_remote"):
        create_app(config=ServerSecurityConfig(host="0.0.0.0", allow_remote=False))

    # 2. Wildcard CORS forbidden
    with pytest.raises(ValueError, match="Wildcard"):
        create_app(config=ServerSecurityConfig(allowed_origins=["*"]))

    with AurelEngine(model_dir, backend="auto", max_context_length=64) as engine:
        sec_cfg = ServerSecurityConfig(
            models_dir=sample_models_dir,
            api_key="super-secret-test-key",
            max_request_body_bytes=512,
            max_batch_size=2,
            rate_limit_requests=10,
            rate_limit_window_seconds=60.0,
        )
        app = create_app(engine=engine, config=sec_cfg)
        client = TestClient(app, raise_server_exceptions=False)

        # 3. Default CORS does NOT return wildcard '*'
        r_health = client.get("/health", headers={"Origin": "https://evil.example"})
        assert r_health.headers.get("access-control-allow-origin") is None

        # 4. API key enforcement (including non-ASCII Bearer token -> 401, not 500)
        assert client.get("/v1/models").status_code == 401
        assert (
            client.get("/v1/models", headers={"Authorization": "Bearer wrong-key"}).status_code
            == 401
        )
        assert (
            client.get("/v1/models", headers=[(b"authorization", b"Bearer caf\xe9")]).status_code
            == 401
        )
        auth = {"Authorization": "Bearer super-secret-test-key"}
        assert client.get("/v1/models", headers=auth).status_code == 200

        # 5. Oversized request body -> 413
        big_payload = {"prompt": "a" * 1024, "max_tokens": 2}
        r_big = client.post("/api/v1/generate", json=big_payload, headers=auth)
        assert r_big.status_code == 413

        # 6. Invalid schema / bounds -> 422 (tested independently for bounds AND unknown field)
        r_bad_temp = client.post(
            "/api/v1/generate",
            json={"prompt": "hello", "temperature": -5.0},
            headers=auth,
        )
        assert r_bad_temp.status_code == 422
        assert "Traceback" not in r_bad_temp.text

        r_bad_extra = client.post(
            "/api/v1/generate",
            json={"prompt": "hello", "unknown_field": 1},
            headers=auth,
        )
        assert r_bad_extra.status_code == 422
        assert "Traceback" not in r_bad_extra.text

        # 7. Path traversal on /api/v1/inspect -> 403
        r_trav = client.post(
            "/api/v1/inspect", json={"model_name": "../secret_model"}, headers=auth
        )
        assert r_trav.status_code == 403
        assert "Traceback" not in r_trav.text

        # 8. Batch size exceeding server cap -> 400
        r_batch = client.post(
            "/api/v1/batch",
            json={"prompts": ["a", "b", "c"], "max_tokens": 2},
            headers=auth,
        )
        assert r_batch.status_code == 400

        # 9. Rate limiting -> 429 once window quota is exhausted
        statuses = [client.get("/v1/models", headers=auth).status_code for _ in range(12)]
        assert 429 in statuses


# -----------------------------------------------------------------------------
# CodeRabbit QA Regressions: Empty EOS Chat Response & Concurrent Unload Safety
# -----------------------------------------------------------------------------
def test_http_chat_completions_empty_eos_returns_empty_string(tmp_path: Path) -> None:
    """When generation terminates immediately on EOS, /v1/chat/completions must return
    content == '' (never fabricated whitespace like ' ')."""
    spec = build_charlatan_v1_spec(seed=919)
    probe_dir = write_safetensors_model(tmp_path / "eos_probe", spec, dtype="FP32")

    chat_prompt = "user: hello world\nassistant:"
    with AurelEngine(probe_dir, backend="scalar", max_context_length=64) as probe_eng:
        probe_out = probe_eng.generate(
            chat_prompt, GenerationConfig(max_new_tokens=1, temperature=0.0, ignore_eos=True)
        )
        first_tok = probe_out.generated_token_ids[0]

    # Swap EOS row (id=2) with first_tok row in lm_head.weight so step 0 greedily emits EOS
    eos_id = int(spec.config["eos_token_id"])
    if first_tok != eos_id:
        lm_w = spec.weights["lm_head.weight"].copy()
        lm_w[[eos_id, first_tok]] = lm_w[[first_tok, eos_id]]
        spec.weights["lm_head.weight"] = lm_w

    eos_dir = write_safetensors_model(tmp_path / "eos_immediate", spec, dtype="FP32")
    with AurelEngine(eos_dir, backend="scalar", max_context_length=64) as engine:
        app = create_app(engine=engine, config=ServerSecurityConfig(rate_limit_requests=100))
        client = TestClient(app)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 8,
                "temperature": 0.0,
                "ignore_eos": False,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["choices"][0]["finish_reason"] == "eos"
        assert body["choices"][0]["message"]["role"] == "assistant"
        assert body["choices"][0]["message"]["content"] == ""
        assert body["usage"]["completion_tokens"] == 0


def test_python_concurrent_unload_and_reentrant_callback_safety(sample_models_dir: Path) -> None:
    """Concurrent native unload() during GIL-released generate() and re-entrant unload()
    from inside stream_cb must never crash or commit UAF."""
    model_dir = sample_models_dir / "charlatan_tiny"
    native = require_native()

    # 1. Direct native InferenceEngine concurrent generate() + unload() across threads
    for _ in range(5):
        eng = native.InferenceEngine()
        opts = native.RuntimeLoadOptions()
        opts.auto_select_backend = False
        opts.backend = native.BackendType.CpuScalar
        opts.max_context_length = 64
        eng.load(str(model_dir), opts)

        params = native.SamplingParams()
        params.max_new_tokens = 12
        params.temperature = 0.0
        params.ignore_eos = True

        started = threading.Event()
        outcomes: list[str] = []

        def _worker() -> None:
            started.set()
            try:
                res = eng.generate("hello world", params, None)
                assert res.generated_tokens == 12
                outcomes.append("completed")
            except AurelError as exc:
                assert getattr(exc, "code_name", "") == "RuntimeError"
                outcomes.append("unloaded_before_start")

        t = threading.Thread(target=_worker)
        t.start()
        started.wait(timeout=2.0)
        eng.unload()
        t.join(timeout=10.0)
        assert not t.is_alive()
        assert len(outcomes) == 1
        assert not eng.is_loaded()

    # 2. Re-entrant unload() inside Python stream_cb raises cleanly without UAF
    with AurelEngine(model_dir, backend="scalar", max_context_length=64) as engine:
        reentrant_errors: list[Exception] = []

        def _bad_cb(_chunk) -> bool:
            try:
                engine.unload()
            except Exception as exc:
                reentrant_errors.append(exc)
                raise
            return True

        with pytest.raises(AurelError):
            engine.generate(
                "hello world",
                GenerationConfig(max_new_tokens=4, temperature=0.0, ignore_eos=True),
                stream_cb=_bad_cb,
            )
        assert len(reentrant_errors) == 1
        assert isinstance(reentrant_errors[0], AurelError)
        assert engine.is_loaded


def test_setup_py_marks_distribution_non_pure_when_native_ext_present(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Execute setup.py and verify wheel/sdist packaging and AUREL_ALLOW_PURE_WHEEL gating."""
    import importlib.util
    import sys
    import sysconfig

    import setuptools

    setup_path = REPO_ROOT / "setup.py"
    assert setup_path.is_file()

    def _exec_setup(argv: list[str]) -> tuple[object, dict[str, object]]:
        captured: dict[str, object] = {}

        def _capture_setup(**kwargs):
            captured.update(kwargs)

        monkeypatch.setattr(sys, "argv", argv)
        monkeypatch.setattr(setuptools, "setup", _capture_setup)
        spec = importlib.util.spec_from_file_location("_aurel_setup_exec_check", setup_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, captured

    # 1. bdist_wheel bundles ONLY active ABI native extension and marks wheel non-pure
    mod, captured = _exec_setup(["setup.py", "bdist_wheel"])
    distclass = captured["distclass"]
    cmdclass = captured["cmdclass"]
    package_data = captured["package_data"]

    expected_ext = f"_aurel_native{sysconfig.get_config_var('EXT_SUFFIX')}"
    assert package_data == {"aurel": [expected_ext]}
    assert "sdist" in cmdclass

    dist = distclass({"name": "aurel", "version": "0.1.0"})
    assert dist.has_ext_modules() is True

    assert "bdist_wheel" in cmdclass
    wheel_cmd = cmdclass["bdist_wheel"](dist)
    wheel_cmd.ensure_finalized()
    assert wheel_cmd.root_is_pure is False
    tag = "-".join(wheel_cmd.get_tag())
    assert tag != "py3-none-any"

    # 2. sdist MUST skip bundling prebuilt native binaries
    _, sdist_captured = _exec_setup(["setup.py", "sdist"])
    assert sdist_captured["package_data"] == {}
    sdist_dist = sdist_captured["distclass"]({"name": "aurel", "version": "0.1.0"})
    assert sdist_dist.has_ext_modules() is False

    # 3. Binary-less bdist_wheel refuses pure wheel unless AUREL_ALLOW_PURE_WHEEL=1
    empty_repo = tmp_path / "empty_repo"
    (empty_repo / "python" / "aurel").mkdir(parents=True)
    monkeypatch.setattr(mod, "_REPO_ROOT", empty_repo)
    monkeypatch.delenv("AUREL_ALLOW_PURE_WHEEL", raising=False)
    monkeypatch.setattr(sys, "argv", ["setup.py", "bdist_wheel"])
    pure_dist = distclass({"name": "aurel", "version": "0.1.0"})
    wheel_no_bin = cmdclass["bdist_wheel"](pure_dist)
    with pytest.raises(RuntimeError, match="AUREL_ALLOW_PURE_WHEEL"):
        wheel_no_bin.ensure_finalized()

    monkeypatch.setenv("AUREL_ALLOW_PURE_WHEEL", "1")
    wheel_pure_ok = cmdclass["bdist_wheel"](pure_dist)
    wheel_pure_ok.ensure_finalized()
    assert wheel_pure_ok.root_is_pure is True

    # 4. Mismatched-ABI-only directory must raise an explicit RuntimeError
    fake_repo = tmp_path / "fake_repo"
    fake_pkg = fake_repo / "python" / "aurel"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "_aurel_native.cpython-399-wrong_abi.so").write_bytes(b"fake")
    monkeypatch.setattr(mod, "_REPO_ROOT", fake_repo)
    with pytest.raises(RuntimeError, match="ABI-mismatched"):
        mod._has_bundled_native_extension()


def test_http_streaming_finish_reason_model_id_and_batch_cancel(sample_models_dir: Path) -> None:
    """SSE endpoints report 'length' on max_tokens and actual configured model_id; CancelToken stops batch."""
    import json

    model_dir = sample_models_dir / "charlatan_tiny"
    native = require_native()
    with AurelEngine(model_dir, backend="scalar", max_context_length=64) as engine:
        cfg = ServerSecurityConfig(
            models_dir=sample_models_dir,
            model_id="charlatan-actual",
            rate_limit_requests=100,
        )
        app = create_app(engine=engine, config=cfg)
        client = TestClient(app)

        # 1. Non-streaming completion reports actual configured model_id (not caller spoofed model)
        r = client.post(
            "/v1/completions",
            json={
                "model": "spoofed-other-model",
                "prompt": "hello world",
                "max_tokens": 2,
                "ignore_eos": True,
            },
        )
        assert r.status_code == 200
        assert r.json()["model"] == "charlatan-actual"

        # 2. SSE streaming terminated at max_tokens reports finish_reason='length'
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "spoofed-other-model",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 2,
                "stream": True,
                "ignore_eos": True,
            },
        ) as resp:
            assert resp.status_code == 200
            data_lines = [ln[6:] for ln in resp.iter_lines() if ln.startswith("data: ")]
            assert data_lines[-1] == "[DONE]"
            events = [json.loads(payload) for payload in data_lines[:-1]]
            assert len(events) == 2
            assert events[0]["model"] == "charlatan-actual"
            assert events[0]["choices"][0]["finish_reason"] is None
            assert events[-1]["choices"][0]["finish_reason"] == "length"

        # 3. Native CancelToken cancels generate_batch immediately when pre-cancelled
        cancel_tok = native.CancelToken()
        cancel_tok.cancel()
        assert cancel_tok.is_cancelled() is True
        batch_out = engine.generate_batch(
            ["hello world", "aurel test"],
            GenerationConfig(max_new_tokens=4, temperature=0.0, ignore_eos=True),
            cancel_token=cancel_tok,
        )
        assert len(batch_out) == 2
        assert all(o.finish_reason == "cancelled" for o in batch_out)
        assert all(o.generated_tokens == 0 for o in batch_out)


def test_pybind_params_snapshot_during_stream_cb_mutation_and_bounded_stream_queue(
    sample_models_dir: Path,
) -> None:
    """Mutating SamplingParams inside stream_cb must not corrupt/UAF native generation,
    and bounded stream_generate handles slow consumption + early break without deadlock."""
    import time

    model_dir = sample_models_dir / "charlatan_tiny"
    native = require_native()

    # 1. Baseline greedy output
    eng = native.InferenceEngine()
    opts = native.RuntimeLoadOptions()
    opts.auto_select_backend = False
    opts.backend = native.BackendType.CpuScalar
    opts.max_context_length = 64
    eng.load(str(model_dir), opts)

    base_params = native.SamplingParams()
    base_params.max_new_tokens = 8
    base_params.temperature = 0.0
    base_params.ignore_eos = True
    baseline = eng.generate("hello world", base_params, None)

    # Mutate params.stop_sequences, stop_token_ids, max_new_tokens on EVERY token callback!
    mut_params = native.SamplingParams()
    mut_params.max_new_tokens = 8
    mut_params.temperature = 0.0
    mut_params.ignore_eos = True
    mut_params.stop_sequences = ["NEVER_MATCH_INITIAL"]

    def _mutating_cb(tok) -> bool:
        mut_params.stop_sequences = [f"MUT_{tok.step_index}_{i}" for i in range(32)]
        mut_params.stop_token_ids = [int(tok.token_id)]
        mut_params.max_new_tokens = 1
        return True

    mut_res = eng.generate("hello world", mut_params, _mutating_cb)
    assert list(mut_res.generated_token_ids) == list(baseline.generated_token_ids)
    assert mut_res.generated_tokens == 8
    eng.unload()

    # 2. Bounded stream_generate queue handles slow consumer + early break cleanly
    with AurelEngine(model_dir, backend="scalar", max_context_length=64) as py_eng:
        with pytest.raises(ValueError, match="max_queue_size"):
            list(py_eng.stream_generate("hello world", max_queue_size=0))

        cfg = GenerationConfig(max_new_tokens=16, temperature=0.0, ignore_eos=True)
        got_slow = []
        for chunk in py_eng.stream_generate("hello world", cfg, max_queue_size=2):
            time.sleep(0.01)
            got_slow.append(chunk)
            if len(got_slow) == 3:
                break
        assert len(got_slow) == 3


def test_cli_sanitization_and_seed_validation_regressions(tmp_path: Path) -> None:
    """Verify Python sanitize_terminal_text and native aurel_cli seed + terminal sanitization."""
    from cli.aurel_cli import sanitize_terminal_text

    # 1. Python sanitize_terminal_text(max_len=None) preserves >65536 chars, \n, \t, strips CSI/OSC/C1
    long_body = ("line1\tcol2\n" * 8000)  # 88,000 chars (> 65536)
    dirty = (
        "\x1b[31mRED\x1b[0m"
        "\x1b]0;EvilWindowTitle\x07"
        "\x1b]8;;https://evil.example\x1b\\link\x1b]8;;\x1b\\"
        "\x80\x9b31mC1\x9f"
        "\x00\x07\x7f"
        + long_body
    )
    cleaned = sanitize_terminal_text(dirty, max_len=None)
    assert "\x1b" not in cleaned
    assert "EvilWindowTitle" not in cleaned
    assert "\x80" not in cleaned and "\x9b" not in cleaned and "\x9f" not in cleaned
    assert "\x00" not in cleaned and "\x07" not in cleaned and "\x7f" not in cleaned
    assert cleaned.endswith(long_body)
    assert len(cleaned) > 65536
    assert "\n" in cleaned and "\t" in cleaned

    # 2. Native aurel_cli binary: rejects " -1" for --seed and preserves \n/\t while stripping ANSI
    candidates = [
        REPO_ROOT / "build" / "aurel_cli.exe",
        REPO_ROOT / "build" / "Release" / "aurel_cli.exe",
        REPO_ROOT / "build" / "aurel_cli",
    ]
    binary = next((c for c in candidates if c.is_file()), None)
    if binary is None:
        pytest.skip("Native aurel_cli binary not built in build/")

    spec = build_charlatan_v1_spec(seed=707)
    # Give every non-special token (other than prompt words) a unique string containing
    # \t, \n, CSI, and OSC escapes, and ensure greedy decoding picks a non-special token.
    target_tok_id = 5
    for idx in range(3, len(spec.vocab)):
        if spec.vocab[idx] not in ("hello", "world"):
            spec.vocab[idx] = f"ok{idx}\tcol\nline2\x1b[31mCLEAN\x1b[0m\x1b]0;OWNED\x07"
    probe_dir = write_safetensors_model(tmp_path / "cli_sanitize_probe", spec, dtype="FP32")
    with AurelEngine(probe_dir, backend="scalar", max_context_length=64) as probe_eng:
        probe_out = probe_eng.generate(
            "hello world", GenerationConfig(max_new_tokens=1, temperature=0.0, ignore_eos=True)
        )
        first_tok = probe_out.generated_token_ids[0]
    if first_tok != target_tok_id:
        lm_w = spec.weights["lm_head.weight"].copy()
        lm_w[[target_tok_id, first_tok]] = lm_w[[first_tok, target_tok_id]]
        spec.weights["lm_head.weight"] = lm_w
    model_dir = write_safetensors_model(tmp_path / "cli_sanitize_model", spec, dtype="FP32")

    # Rejects leading-whitespace negative seed " -1"
    bad_seed = subprocess.run(
        [
            str(binary),
            "run",
            str(model_dir),
            "--prompt",
            "hello world",
            "--seed",
            " -1",
            "--max-tokens",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_seed.returncode != 0

    # Generated text preserves \n and \t while stripping ANSI CSI/OSC sequences
    ok_run = subprocess.run(
        [
            str(binary),
            "run",
            str(model_dir),
            "--prompt",
            "hello world",
            "--max-tokens",
            "2",
            "--ignore-eos",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_run.returncode == 0
    assert "\x1b" not in ok_run.stdout
    assert "OWNED" not in ok_run.stdout
    assert "CLEAN" in ok_run.stdout
    assert "\t" in ok_run.stdout and "\n" in ok_run.stdout


def test_benchmark_runner_failure_notice_and_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """run_benchmarks.py renders explicit FAILED/SKIPPED notices and returns exit code 1 on failure."""
    from benchmarks import run_benchmarks

    failed_report = {
        "suite": "ops",
        "environment": {"timestamp_utc": "2026-01-01T00:00:00Z", "os": "test"},
        "native_ops": {"status": "failed", "returncode": 2, "stderr": "boom"},
    }
    md_failed = run_benchmarks.render_markdown_summary(failed_report)
    assert "FAILED" in md_failed and "boom" in md_failed

    skipped_report = {
        "suite": "ops",
        "environment": {"timestamp_utc": "2026-01-01T00:00:00Z", "os": "test"},
        "native_ops": {"status": "skipped", "reason": "binary missing"},
    }
    md_skipped = run_benchmarks.render_markdown_summary(skipped_report)
    assert "SKIPPED" in md_skipped and "binary missing" in md_skipped

    monkeypatch.setattr(run_benchmarks, "run_benchmark_suite", lambda **_kw: failed_report)
    rc = run_benchmarks.main(["--suite", "ops", "--markdown"])
    assert rc == 1
    assert "FAILED" in capsys.readouterr().out


def test_stream_generate_unload_mid_stream_full_queue_no_deadlock(sample_models_dir: Path) -> None:
    """Calling unload() or generate() mid-stream_generate with full token_queue (maxsize=1)
    must complete promptly without deadlocking."""
    import time

    model_dir = sample_models_dir / "charlatan_tiny"

    # 1. Consumer calls engine.unload() while stream_generate producer is blocked on full queue
    engine = AurelEngine(model_dir, backend="scalar", max_context_length=64)
    cfg = GenerationConfig(max_new_tokens=32, temperature=0.0, ignore_eos=True)
    gen = engine.stream_generate("hello world", cfg, max_queue_size=1)
    first = next(gen)
    assert first.step_index == 0
    # Give worker thread a moment to fill max_queue_size=1 and block on put()
    time.sleep(0.05)

    t0 = time.monotonic()
    engine.unload()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"engine.unload() deadlocked/stalled for {elapsed:.2f}s"
    assert not engine.is_loaded
    gen.close()

    # 2. Consumer calls engine.generate() while another stream_generate is paused with full queue
    with AurelEngine(model_dir, backend="scalar", max_context_length=64) as engine2:
        gen2 = engine2.stream_generate("hello world", cfg, max_queue_size=1)
        _ = next(gen2)
        time.sleep(0.05)
        t1 = time.monotonic()
        quick = engine2.generate(
            "hello world",
            GenerationConfig(max_new_tokens=2, temperature=0.0, ignore_eos=True),
        )
        assert (time.monotonic() - t1) < 2.0
        assert quick.generated_tokens == 2
        gen2.close()


def test_stateful_streaming_ansi_sanitizer_python_and_native_cli(tmp_path: Path) -> None:
    """Split ANSI/CSI/OSC/ESC sequences across token chunks must be stripped cleanly in both
    Python CLI (`TerminalStreamSanitizer`) and native `aurel_cli --stream`."""
    from cli.aurel_cli import TerminalStreamSanitizer, sanitize_terminal_text

    # 1. Python TerminalStreamSanitizer across arbitrary chunk boundaries
    chunks = [
        "hello ",
        "\x1b[",
        "31mred",
        "\x1b",
        "[0m ",
        "\x1b]0;Evil",
        "Title\x07",
        "\x1b]8;;https://evil.example\x1b",
        "\\link\x1b]8;;\x1b\\",
        "\x80\x9b",
        "\tok\n",
    ]
    full_str = "".join(chunks)
    san = TerminalStreamSanitizer()
    streamed_clean = "".join(san.feed(c) for c in chunks) + san.flush()
    assert streamed_clean == sanitize_terminal_text(full_str, max_len=None)
    assert streamed_clean == "hello red link\tok\n"
    assert "\x1b" not in streamed_clean
    assert "Evil" not in streamed_clean

    # 2. Native aurel_cli --stream with a split CSI sequence across two tokens
    candidates = [
        REPO_ROOT / "build" / "aurel_cli.exe",
        REPO_ROOT / "build" / "Release" / "aurel_cli.exe",
        REPO_ROOT / "build" / "aurel_cli",
    ]
    binary = next((c for c in candidates if c.is_file()), None)
    if binary is None:
        pytest.skip("Native aurel_cli binary not built in build/")

    spec = build_charlatan_v1_spec(seed=719)
    probe_dir = write_safetensors_model(tmp_path / "split_ansi_probe", spec, dtype="FP32")
    with AurelEngine(probe_dir, backend="scalar", max_context_length=64) as probe_eng:
        probe_out = probe_eng.generate(
            "hello world", GenerationConfig(max_new_tokens=2, temperature=0.0, ignore_eos=True)
        )
        tok0, tok1 = probe_out.generated_token_ids[0], probe_out.generated_token_ids[1]

    # Pick a seed with two distinct non-prompt greedy output tokens so the split-ANSI check always runs
    assert tok0 != tok1
    assert spec.vocab[tok0] not in ("hello", "world")
    assert spec.vocab[tok1] not in ("hello", "world")
    spec.vocab[tok0] = "PRE\x1b["
    spec.vocab[tok1] = "31mRED\x1b[0m"
    model_dir = write_safetensors_model(tmp_path / "split_ansi_model", spec, dtype="FP32")

    res_stream = subprocess.run(
        [
            str(binary),
            "run",
            str(model_dir),
            "--prompt",
            "hello world",
            "--max-tokens",
            "2",
            "--ignore-eos",
            "--stream",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_stream.returncode == 0
    assert "\x1b" not in res_stream.stdout
    assert "31m" not in res_stream.stdout
    assert "PRE" in res_stream.stdout and "RED" in res_stream.stdout


def test_benchmark_runner_timeout_handling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """run_benchmarks._run_native_bench handles TimeoutExpired cleanly for both subprocess calls."""
    from benchmarks import run_benchmarks

    fake_bin = tmp_path / "aurel_bench"
    fake_bin.write_bytes(b"fake")
    monkeypatch.setattr(run_benchmarks, "_find_native_bench_binary", lambda: fake_bin)

    # 1. Main benchmark times out -> structured failed dict
    def _timeout_main(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=str(fake_bin), timeout=300)

    monkeypatch.setattr(subprocess, "run", _timeout_main)
    res_main = run_benchmarks._run_native_bench()
    assert res_main["status"] == "failed"
    assert "timed out" in res_main["stderr"]

    # 2. Only --transformer-only isolation run times out -> preserve main data with peak_rss_isolated=False
    calls = {"n": 0}

    def _timeout_iso(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps({"matmul": [], "transformer_inference": {"suite_peak_rss_bytes": 1234}}),
                stderr="",
            )
        raise subprocess.TimeoutExpired(cmd=str(fake_bin), timeout=300)

    monkeypatch.setattr(subprocess, "run", _timeout_iso)
    res_iso = run_benchmarks._run_native_bench()
    assert "matmul" in res_iso
    assert res_iso["transformer_inference"]["peak_rss_isolated"] is False
    assert res_iso["transformer_inference"]["suite_peak_rss_bytes"] == 1234
