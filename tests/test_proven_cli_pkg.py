"""Mechanistic proofs for CLI (`gigakv/serve.py`), `manifold_kv` compat shims,
packaging metadata, and benchmark harnesses (`benchmarks/*`).

Covers all verified bugs assigned to `cli-bench-fixer`:
- `#172` P2-1: `_default_kv_budget_gib` NVML UUID/MIG & Intel XPU VRAM probe
- `#173` P1-1 / `#174` P1-1: CLI pass-through, `--model`/`-m`, POSIX `--`, `--dry-run` env
  overrides, whitespace env fallback, `GIGAKV_PROFILE` leak, `SystemExit(str)`, single NVML probe
- `#173` P1-2: Env precedence (`CLI > GIGAKV_* > legacy > profile > default`) & `--absorbed-rv`
- `#173` P2-2: `_probe_model_kv_geometry` VLM `text_config` support
- `#174` P1-2: Unbacked `manifold_1b1b`/`manifold_2b1b` rejection & `D=128` table, `manifold_kv`
  `__mp_main__` shim preservation
- `#174` P0-1..P0-5, P1-3: Benchmark scripts (`run_box1..4`, `repro_redhat.sh`,
  `colab_h100_repro.ipynb`, `plot_gigakv_pareto.py`, `benchmarks/README.md`)
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import gigakv
import gigakv.plugin as plugin
import gigakv.serve as serve
from gigakv.vllm_ops import _should_use_fp8_mma, get_manifold_preset

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
BOXES_DIR = BENCH_DIR / "boxes"


def _load_plotter():
    spec = importlib.util.spec_from_file_location(
        "plot_gigakv_pareto", BENCH_DIR / "plot_gigakv_pareto.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_gigakv_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate os.environ completely so direct mutations inside non-dry-run tests never leak
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GIGAKV_", "GIGA_KV", "MANIFOLD_KV", "VLLM_MANIFOLD_"))
    }
    monkeypatch.setattr(os, "environ", clean)


# ---------------------------------------------------------------------------
# 1. CLI pass-through, `--model`/`-m`, POSIX `--`, `--dry-run`, 1b1b/2b1b
# ---------------------------------------------------------------------------


def test_serve_cli_flag_before_model_and_model_opt_and_double_dash(monkeypatch, capsys):
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setattr(serve, "have_vllm", lambda: False)

    # Preceding unknown flags with values MUST NOT have their values stolen as MODEL
    rc = serve.main(["--dry-run", "--port", "8000", "Qwen/Qwen3-8B"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-8B --kv-cache-dtype giga_5b5b --port 8000"

    rc = serve.main(["--dry-run", "--host", "0.0.0.0", "--port", "8000", "Qwen/Qwen3-30B"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == (
        "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-30B "
        "--kv-cache-dtype giga_5b5b --host 0.0.0.0 --port 8000"
    )

    # `--port=8000` and known boolean flags before MODEL
    rc = serve.main(["--dry-run", "--port=8000", "--enforce-eager", "Qwen/Qwen3-8B"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == (
        "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-8B "
        "--kv-cache-dtype giga_5b5b --port=8000 --enforce-eager"
    )

    # Explicit `--model`, `--model=`, and `-m` leave zero dangling `--model` in passthrough
    for args in (
        ["--dry-run", "--model", "Qwen/Qwen3-30B", "--port", "8001"],
        ["--dry-run", "--model=Qwen/Qwen3-30B", "--port", "8001"],
        ["--dry-run", "-m", "Qwen/Qwen3-30B", "--port", "8001"],
    ):
        assert serve.main(args) == 0
        out = capsys.readouterr().out.strip()
        assert out == (
            "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-30B "
            "--kv-cache-dtype giga_5b5b --port 8001"
        )

    # POSIX `--` forwards post-`--` flags verbatim without gigakv-serve parsing them
    rc = serve.main(
        ["--dry-run", "Qwen/Qwen3-8B", "--", "--profile", "not-a-gigakv-profile", "--rotation", "custom"]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == (
        "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-8B --kv-cache-dtype giga_5b5b "
        "--profile not-a-gigakv-profile --rotation custom"
    )

    # `allow_abbrev=False`: `--max-model-len` must pass straight through, never collide with `--max-demote-tier`
    rc = serve.main(["--dry-run", "--max-model-len", "32768", "Qwen/Qwen3-8B"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.endswith("--max-model-len 32768")

    # `#208` P1-5: unlisted vLLM bool flags (`--headless`, `--calculate-kv-scales`) and multi-value flags
    assert serve.main(["--dry-run", "--headless", "Qwen/Qwen3-8B"]) == 0
    assert capsys.readouterr().out.strip() == (
        "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-8B --kv-cache-dtype giga_5b5b --headless"
    )
    assert serve.main(["--dry-run", "--served-model-name", "alias_a", "alias_b", "Qwen/Qwen3-8B"]) == 0
    assert capsys.readouterr().out.strip() == (
        "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-8B "
        "--kv-cache-dtype giga_5b5b --served-model-name alias_a alias_b"
    )
    # `#223` catch #1: plain candidate before variadic flag MUST NOT be stolen by trailing alias
    assert serve.main(
        ["--dry-run", "--port", "8000", "Qwen/Qwen3-8B", "--served-model-name", "alias1", "alias2"]
    ) == 0
    assert capsys.readouterr().out.strip() == (
        "MANIFOLD_KV=giga_5b5b vllm serve Qwen/Qwen3-8B "
        "--kv-cache-dtype giga_5b5b --port 8000 --served-model-name alias1 alias2"
    )

    # `#208` P1-5: conflicting `--kv-cache-dtype` after `--` rejected with exit code 2
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B", "--", "--kv-cache-dtype", "fp8"]) == 2
    assert "conflicting --kv-cache-dtype" in capsys.readouterr().err

    # `#208` P1-5: invalid numeric args (NaN/Inf/out-of-range) rejected with exit code 2
    for bad_args in (
        ["--dry-run", "--demote-high-water", "nan", "Qwen/Qwen3-8B"],
        ["--dry-run", "--demote-high-water", "1.5", "Qwen/Qwen3-8B"],
        ["--dry-run", "--demote-high-water", "0.0", "Qwen/Qwen3-8B"],
        ["--dry-run", "--protected-recent-turns", "-1", "Qwen/Qwen3-8B"],
        ["--dry-run", "--protected-recent-pages", "-2", "Qwen/Qwen3-8B"],
        ["--dry-run", "--kv-budget-gib", "inf", "Qwen/Qwen3-8B"],
        ["--dry-run", "--kv-budget-gib", "-4", "Qwen/Qwen3-8B"],
    ):
        assert serve.main(bad_args) == 2
        _ = capsys.readouterr()

    # `#208` P1-5: `manifold-kv-serve --version` uses invoked prog name
    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/manifold-kv-serve", "--version"])
    with pytest.raises(SystemExit) as v_exc:
        serve.main(["--version"])
    assert v_exc.value.code == 0
    assert capsys.readouterr().out.strip().startswith("manifold-kv-serve ")

    # Missing MODEL with preceding flag errors cleanly (does not treat `8000` as MODEL or lie about `--dry-run`)
    with pytest.raises(SystemExit) as excinfo:
        serve.main(["--dry-run", "--port", "8000"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "MODEL is required unless --list-kv-cache-dtypes is used" in err
    assert "--dry-run" not in err


def test_serve_dry_run_emits_all_cli_overrides_and_rejects_unbacked_1b1b_2b1b(monkeypatch, capsys):
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setattr(serve, "have_vllm", lambda: False)

    rc = serve.main(
        [
            "--dry-run",
            "--kv-cache-dtype",
            "giga_4b4b",
            "--auto-demote",
            "--anchor-page-16",
            "--dual-band-dc",
            "--skip-l0-keys",
            "--value-coherence",
            "--absorbed-rv",
            "--rotation",
            "rht2",
            "Qwen/Qwen3-8B",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip()
    for expected in (
        "MANIFOLD_KV=giga_4b4b",
        "VLLM_MANIFOLD_AUTO_DEMOTE=1",
        "VLLM_MANIFOLD_ANCHOR_PAGE_16=1",
        "VLLM_MANIFOLD_DUAL_BAND_DC=1",
        "MANIFOLD_KV_SKIP_L0_KEYS=1",
        "VLLM_MANIFOLD_VALUE_COHERENCE=1",
        "GIGAKV_ABSORBED_RV=1",
        "MANIFOLD_KV_ABSORBED_RV=1",
        "VLLM_MANIFOLD_ROTATION=rht2",
        "vllm serve Qwen/Qwen3-8B --kv-cache-dtype giga_4b4b",
    ):
        assert expected in out
    # Dry-run must never mutate os.environ
    assert "VLLM_MANIFOLD_AUTO_DEMOTE" not in os.environ
    assert "GIGAKV_ABSORBED_RV" not in os.environ

    # Unbacked research-only presets (`manifold_1b1b`, `manifold_2b1b`) rejected with exit code 2
    for bad_preset in ("manifold_1b1b", "manifold_2b1b", "   "):
        rc_bad = serve.main(["--dry-run", "Qwen/Qwen3-8B", "--kv-cache-dtype", bad_preset])
        assert rc_bad == 2
        _ = capsys.readouterr()

    # `--list-kv-cache-dtypes` includes `D=128` header and clearly separates research-only presets
    assert serve.main(["--list-kv-cache-dtypes"]) == 0
    table = capsys.readouterr().out
    assert "D=128" in table
    assert "[research-only]" in table
    assert "giga_5b5b" in table and "manifold_1b1b" in table and "manifold_2b1b" in table


# ---------------------------------------------------------------------------
# 2. Env precedence, whitespace fallback, GIGAKV_PROFILE leak, absorbed-rv
# ---------------------------------------------------------------------------


def test_serve_env_precedence_whitespace_profile_leak_and_absorbed_rv(monkeypatch, capsys):
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setattr(serve, "have_vllm", lambda: False)

    # Whitespace-only GIGAKV_DTYPE falls through to MANIFOLD_KV
    monkeypatch.setenv("GIGAKV_DTYPE", "   ")
    monkeypatch.setenv("MANIFOLD_KV", "giga_4b4b")
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B"]) == 0
    out = capsys.readouterr().out.strip()
    assert "--kv-cache-dtype giga_4b4b" in out

    # Env `GIGAKV_PROFILE` honored when no CLI `--profile` is passed
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setenv("GIGAKV_PROFILE", "agent-parallel-longctx")
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B"]) == 0
    out = capsys.readouterr().out
    assert "--kv-cache-dtype manifold_4b_s4d2b" in out
    assert "VLLM_MANIFOLD_ANCHOR_PAGE_16=1" in out

    # Legacy `MANIFOLD_KV` beats `GIGAKV_PROFILE`, `GIGAKV_DTYPE` beats `MANIFOLD_KV`, CLI beats all
    monkeypatch.setenv("MANIFOLD_KV", "giga_4b4b")
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B"]) == 0
    assert "--kv-cache-dtype giga_4b4b" in capsys.readouterr().out

    monkeypatch.setenv("GIGAKV_DTYPE", "giga_5b5b")
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B"]) == 0
    assert "--kv-cache-dtype giga_5b5b" in capsys.readouterr().out

    assert serve.main(["--dry-run", "Qwen/Qwen3-8B", "--kv-cache-dtype", "giga_2b2b"]) == 0
    assert "--kv-cache-dtype giga_2b2b" in capsys.readouterr().out

    # `--profile enterprise` must NOT clobber explicit `GIGAKV_DTYPE=giga_4b4b`
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setenv("GIGAKV_DTYPE", "giga_4b4b")
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B", "--profile", "enterprise"]) == 0
    out = capsys.readouterr().out
    assert "--kv-cache-dtype giga_4b4b" in out
    assert "VLLM_MANIFOLD_AUTO_DEMOTE=0" in out

    # `--absorbed-rv` beats `GIGAKV_ABSORBED_RV=0`
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setenv("GIGAKV_ABSORBED_RV", "0")
    assert serve.main(["--dry-run", "--absorbed-rv", "Qwen/Qwen3-8B"]) == 0
    out = capsys.readouterr().out
    assert "GIGAKV_ABSORBED_RV=1" in out and "MANIFOLD_KV_ABSORBED_RV=1" in out

    # Profile leak fix: stale `GIGAKV_PROFILE=agent-parallel-longctx` in env + CLI `--profile enterprise`
    # updates `GIGAKV_PROFILE=enterprise` and clears `MANIFOLD_KV_PROFILE` so `plugin.register()` never
    # injects `VLLM_MANIFOLD_ANCHOR_PAGE_16=1`.
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setenv("GIGAKV_PROFILE", "agent-parallel-longctx")
    monkeypatch.setenv("MANIFOLD_KV_PROFILE", "agent-parallel-longctx")
    fake_cli = types.ModuleType("vllm.entrypoints.cli.main")

    def _fake_main(argv):
        plugin.reset_registration()
        plugin.register(force=True)
        return 0

    fake_cli.main = _fake_main
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", fake_cli)
    monkeypatch.setattr(serve, "have_vllm", lambda: True)
    monkeypatch.setattr(plugin, "have_vllm", lambda: False)
    assert serve.main(["Qwen/Qwen3-8B", "--profile", "enterprise"]) == 0
    assert os.environ.get("GIGAKV_PROFILE") == "enterprise"
    assert "MANIFOLD_KV_PROFILE" not in os.environ
    assert os.environ.get("VLLM_MANIFOLD_AUTO_DEMOTE") == "0"
    assert os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16") is None

    # `#208` P1-5 & `#223` catch #3: Switching from `agent-parallel-longctx` to `--profile enterprise`
    # clears mutually-exclusive stale knobs in BOTH dry-run AND real non-dry-run `os.environ`
    _clean_gigakv_env(monkeypatch)
    plugin.apply_profile("agent-parallel-longctx", environ=os.environ)
    assert os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16") == "1"
    monkeypatch.setattr(serve, "have_vllm", lambda: False)
    assert serve.main(["--dry-run", "--profile", "enterprise", "Qwen/Qwen3-8B"]) == 0
    out_sw = capsys.readouterr().out
    assert "VLLM_MANIFOLD_ANCHOR_PAGE_16=1" not in out_sw
    assert "VLLM_MANIFOLD_DUAL_BAND_DC=1" not in out_sw
    # Non-dry-run launch MUST pop stale agent-parallel-longctx knobs from live `os.environ`
    fake_cli2 = types.ModuleType("vllm.entrypoints.cli.main")
    fake_cli2.main = lambda argv: 0
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", fake_cli2)
    monkeypatch.setattr(serve, "have_vllm", lambda: True)
    assert serve.main(["Qwen/Qwen3-8B", "--profile", "enterprise"]) == 0
    assert "VLLM_MANIFOLD_ANCHOR_PAGE_16" not in os.environ
    assert "VLLM_MANIFOLD_DUAL_BAND_DC" not in os.environ
    assert os.environ.get("VLLM_MANIFOLD_AUTO_DEMOTE") == "0"
    _ = capsys.readouterr()

    # `#208` P1-2 & `#223` catch #3: Typo env var emits close-match warning; known `GIGAKV_2B_CODEBOOK` does NOT
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setattr(serve, "have_vllm", lambda: False)
    monkeypatch.setenv("GIGAKV_2B_CODEBOOK", "lm2")
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B"]) == 0
    assert "unrecognized" not in capsys.readouterr().err
    monkeypatch.setenv("GIGAKV_AUTO_DEMOTE", "0")
    assert serve.main(["--dry-run", "Qwen/Qwen3-8B"]) == 0
    err_typo = capsys.readouterr().err
    assert "unrecognized GigaKV env var 'GIGAKV_AUTO_DEMOTE'" in err_typo
    assert "VLLM_MANIFOLD_AUTO_DEMOTE" in err_typo


# ---------------------------------------------------------------------------
# 3. `SystemExit(str)` handling & single NVML probe
# ---------------------------------------------------------------------------


def test_serve_system_exit_str_and_single_nvml_probe(monkeypatch, capsys):
    _clean_gigakv_env(monkeypatch)
    probe_calls = {"n": 0}

    def _count_budget(explicit_gib):
        probe_calls["n"] += 1
        return 16.0

    monkeypatch.setattr(serve, "_default_kv_budget_gib", _count_budget)
    monkeypatch.setattr(serve, "have_vllm", lambda: True)

    def _exit_str(argv):
        raise SystemExit("vllm rejected flag")

    fake_cli = types.ModuleType("vllm.entrypoints.cli.main")
    fake_cli.main = _exit_str
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", fake_cli)

    rc = serve.main(["Qwen/Qwen3-8B"])
    assert rc == 1
    assert probe_calls["n"] == 1
    assert "vllm rejected flag" in capsys.readouterr().err

    # Also verify single probe when `--profile` is set
    probe_calls["n"] = 0
    fake_cli.main = lambda argv: (_ for _ in ()).throw(SystemExit(3))
    assert serve.main(["Qwen/Qwen3-8B", "--profile", "enterprise"]) == 3
    assert probe_calls["n"] == 1

    # Missing vLLM exits 2 WITHOUT running NVML probe at all
    probe_calls["n"] = 0
    monkeypatch.setattr(serve, "have_vllm", lambda: False)
    assert serve.main(["Qwen/Qwen3-8B"]) == 2
    assert probe_calls["n"] == 0


# ---------------------------------------------------------------------------
# 4. `#172` P2-1: NVML UUID/MIG & Intel XPU VRAM probe + `#173` P2-2: VLM `text_config`
# ---------------------------------------------------------------------------


def test_serve_nvml_uuid_mig_and_xpu_vram_probe(monkeypatch, tmp_path):
    calls: list[tuple[str, object]] = []

    class _FakeNVML:
        @staticmethod
        def nvmlInit():
            calls.append(("init", None))

        @staticmethod
        def nvmlShutdown():
            calls.append(("shutdown", None))

        @staticmethod
        def nvmlDeviceGetHandleByIndex(idx):
            calls.append(("by_index", idx))
            return ("idx", idx)

        @staticmethod
        def nvmlDeviceGetHandleByUUID(uuid):
            calls.append(("by_uuid", uuid))
            return ("uuid", uuid)

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle):
            return types.SimpleNamespace(free=32 * (1024 ** 3))

    monkeypatch.setitem(sys.modules, "pynvml", _FakeNVML)

    # UUID `CUDA_VISIBLE_DEVICES=GPU-...` calls `nvmlDeviceGetHandleByUUID`, NOT `ByIndex(0)`
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-1234-5678,GPU-9999")
    assert serve._default_kv_budget_gib(None) == 24.0
    assert ("by_uuid", "GPU-1234-5678") in calls
    assert not any(k == "by_index" for k, _ in calls)

    # MIG UUID with bytes-only pynvml fallback
    calls.clear()

    def _bytes_only_uuid(u):
        if isinstance(u, str):
            raise TypeError("bytes required")
        calls.append(("by_uuid_bytes", u))
        return ("uuid", u)

    monkeypatch.setattr(_FakeNVML, "nvmlDeviceGetHandleByUUID", staticmethod(_bytes_only_uuid))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-abcd-ef01")
    assert serve._default_kv_budget_gib(None) == 24.0
    assert ("by_uuid_bytes", b"MIG-abcd-ef01") in calls

    # Integer index still calls `nvmlDeviceGetHandleByIndex(2)`
    calls.clear()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert serve._default_kv_budget_gib(None) == 24.0
    assert ("by_index", 2) in calls

    # Non-NVIDIA Intel XPU fallback (no pynvml, zero torch context init)
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(serve, "_probe_xpu_vram_gib", lambda: 24.0)
    assert serve._default_kv_budget_gib(None) == 24.0
    monkeypatch.setattr(serve, "_probe_xpu_vram_gib", lambda: None)
    assert serve._default_kv_budget_gib(None) == 16.0


def test_serve_vlm_text_config_geometry_probe(tmp_path):
    vlm_dir = tmp_path / "gemma4_vlm"
    vlm_dir.mkdir()
    (vlm_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "vision_config": {"num_hidden_layers": 27, "hidden_size": 1152},
                "text_config": {
                    "num_hidden_layers": 48,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                },
            }
        ),
        encoding="utf-8",
    )
    assert serve._probe_model_kv_geometry(str(vlm_dir)) == (48, 4, 256)

    # GPT-2 / Falcon `n_embd` fallback + TP budget scaling
    gpt_dir = tmp_path / "gpt_like"
    gpt_dir.mkdir()
    (gpt_dir / "config.json").write_text(
        json.dumps({"n_layer": 24, "n_head": 16, "n_embd": 1024}), encoding="utf-8"
    )
    assert serve._probe_model_kv_geometry(str(gpt_dir)) == (24, 16, 64)
    assert serve._extract_tp_from_passthrough(["--tensor-parallel-size", "4"]) == 4
    assert serve._extract_tp_from_passthrough(["-tp=2"]) == 2


# ---------------------------------------------------------------------------
# 5. `manifold_kv` compat shim (`__mp_main__` safety + identity + real CLI)
# ---------------------------------------------------------------------------


def test_manifold_kv_shim_mp_main_and_subprocess_entrypoints():
    env = {"PYTHONPATH": str(REPO_ROOT), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}

    # `runpy.run_path("manifold_kv/serve.py", run_name="__mp_main__")` MUST NOT overwrite `sys.modules["__mp_main__"]`
    code = (
        "import runpy, sys, types\n"
        "sentinel = types.ModuleType('__mp_main__')\n"
        "sys.modules['__mp_main__'] = sentinel\n"
        "ns = runpy.run_path('manifold_kv/serve.py', run_name='__mp_main__')\n"
        "assert sys.modules['__mp_main__'] is sentinel, f'clobbered: {sys.modules[\"__mp_main__\"]}'\n"
        "assert callable(ns['main'])\n"
        "ns2 = runpy.run_path('manifold_kv/plugin.py', run_name='__mp_main__')\n"
        "assert sys.modules['__mp_main__'] is sentinel\n"
        "assert callable(ns2['main'])\n"
        "import gigakv.codec, manifold_kv.codec, gigakv.serve, manifold_kv.serve\n"
        "assert manifold_kv.codec is gigakv.codec\n"
        "assert manifold_kv.serve is gigakv.serve\n"
        "print('SHIM_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SHIM_OK" in proc.stdout

    # Real CLI subprocess invocations via `gigakv.serve` and `manifold_kv.serve`
    p1 = subprocess.run(
        [sys.executable, "-m", "gigakv.serve", "--dry-run", "--port", "8000", "Qwen/Qwen3-8B"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert p1.returncode == 0, p1.stderr
    assert "vllm serve Qwen/Qwen3-8B --kv-cache-dtype giga_5b5b --port 8000" in p1.stdout

    p2 = subprocess.run(
        [sys.executable, "-m", "manifold_kv.serve", "--dry-run", "--auto-demote", "Qwen/Qwen3-8B"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
    )
    assert p2.returncode == 0, p2.stderr
    assert "VLLM_MANIFOLD_AUTO_DEMOTE=1" in p2.stdout

    # `#208` P1-1 & P1-4: packaging markers, GigaKVConfig export, preset normalization, __dir__ hygiene, all 11 shims guarded
    import manifold_kv

    assert gigakv.GigaKVConfig is gigakv.ManifoldKVConfig
    assert manifold_kv.GigaKVConfig is gigakv.ManifoldKVConfig
    assert gigakv.preset("GKV-4B4B").name == "giga_4b4b"
    assert gigakv.preset("manifold-kv_4b2b").name == "manifold_4b2b"
    assert "codec" in dir(gigakv) and "GigaKVConfig" in dir(gigakv)
    assert "_gigakv" not in dir(manifold_kv) and "_SUBMODULES" not in dir(manifold_kv)
    assert (REPO_ROOT / "gigakv" / "py.typed").is_file()
    assert (REPO_ROOT / "manifold_kv" / "py.typed").is_file()
    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "3.13" in pyproject_txt and "3.14" in pyproject_txt and "bench = [" in pyproject_txt
    for shim in sorted((REPO_ROOT / "manifold_kv").glob("*.py")):
        if shim.name == "__init__.py":
            continue
        assert 'if __name__.startswith("manifold_kv."):' in shim.read_text(encoding="utf-8"), shim.name


# ---------------------------------------------------------------------------
# 6. `#174` P0-4 & P1-3: `benchmarks/plot_gigakv_pareto.py`
# ---------------------------------------------------------------------------


def test_plot_gigakv_pareto_live_rescan_latest_boxes_standalone_and_gate2_scale(tmp_path):
    plotter = _load_plotter()

    # (a) Stale summary.json with empty accuracy MUST NOT hide live stage2_accuracy.json or vllm-latest
    rdir = tmp_path / "run_stale"
    rdir.mkdir()
    (rdir / "summary.json").write_text(
        json.dumps({"models": {}, "accuracy": {}}), encoding="utf-8"
    )
    (rdir / "stage2_accuracy.json").write_text(
        json.dumps({"mrcr": {"auto": {"auc": 0.458}, "giga_5b5b": {"auc": 0.452}}}),
        encoding="utf-8",
    )
    arm_dir = rdir / "vllm-0.36.0" / "llama_70b" / "auto"
    arm_dir.mkdir(parents=True)
    (arm_dir / "capacity.json").write_text(
        json.dumps({"gpu_blocks": 2000, "kv_capacity_tokens": 32000, "max_concurrency": 2.0}),
        encoding="utf-8",
    )
    (arm_dir / "latency.json").write_text(
        json.dumps({"32": {"metrics": {"avg_latency": 10.0}}}), encoding="utf-8"
    )
    (arm_dir / "serve_1024_512.json").write_text(
        json.dumps({"rates": {"inf": {"trials": [{"metrics": {"output_throughput": 1200.0, "mean_tpot_ms": 15.0, "p99_ttft_ms": 3000.0}}]}}}),
        encoding="utf-8",
    )
    (arm_dir / "serve_8192_512.json").write_text(
        json.dumps({"rates": {"inf": {"trials": [{"metrics": {"output_throughput": 400.0, "mean_tpot_ms": 28.0, "p99_ttft_ms": 12000.0}}]}}}),
        encoding="utf-8",
    )
    # Add giga_4b4b arm on vllm-0.36.0 so Pareto chart has >= 2 points
    g4_dir = rdir / "vllm-0.36.0" / "llama_70b" / "giga_4b4b"
    g4_dir.mkdir(parents=True)
    (g4_dir / "capacity.json").write_text(
        json.dumps({"gpu_blocks": 7200, "kv_capacity_tokens": 115200, "max_concurrency": 7.2}),
        encoding="utf-8",
    )
    (g4_dir / "serve_1024_512.json").write_text(
        json.dumps({"rates": {"inf": {"trials": [{"metrics": {"output_throughput": 1450.0, "mean_tpot_ms": 14.0, "p99_ttft_ms": 1500.0}}]}}}),
        encoding="utf-8",
    )
    (g4_dir / "serve_8192_512.json").write_text(
        json.dumps({"rates": {"inf": {"trials": [{"metrics": {"output_throughput": 1100.0, "mean_tpot_ms": 18.0, "p99_ttft_ms": 2200.0}}]}}}),
        encoding="utf-8",
    )

    agg = plotter.aggregate_results_dir(rdir)
    assert agg["accuracy"]["mrcr"]["giga_5b5b"]["auc"] == pytest.approx(0.452)
    l70_arms = agg["models"]["llama_70b"]["arms"]
    assert l70_arms["bf16"]["capacity"]["gpu_blocks"] == 2000
    assert l70_arms["bf16"]["latency"]["32"]["metrics"]["avg_latency"] == 10.0
    assert "serve_1024_512" in l70_arms["bf16"]
    assert "serve_latest_1024_512" in l70_arms["bf16"]

    # Plotting Hero Visual #1 on a vllm-0.36.0-only box emits a real PNG when matplotlib is available
    has_mpl = importlib.util.find_spec("matplotlib") is not None
    if has_mpl:
        out_png = tmp_path / "pareto_box2.png"
        plotter.plot_hero_pareto(agg, out_png, model_key="llama_70b")
        assert out_png.is_file() and out_png.stat().st_size > 10_000

    # (b) Gate 2 fraction [0.0, 1.0] collapse MUST FAIL (previously vacuously PASSED!)
    collapsed = {
        "models": agg["models"],
        "accuracy": {
            "mrcr": {
                "auto": {"auc": 0.90},
                "fp8": {"auc": 0.85},
                "giga_5b5b": {"auc": 0.00},
            },
            "reasoning": {
                "auto": {"aime25": 0.68, "math500": 0.92},
                "giga_5b5b": {"aime25": 0.678, "math500": 0.92},
            },
        },
    }
    gates = plotter.evaluate_gates(collapsed, primary_model="llama_70b")
    assert gates["gate2_accuracy"]["status"] == "FAIL"

    # (c) Fraction [0.0, 1.0] formatting in `--fill-docs` renders `0.452` as `"45.2%"` (not `"0.5%"`)
    keys = plotter.build_fill_keys(agg)
    assert keys["mrcr_auc_giga_5b5b"] == "45.2%"
    assert keys["mrcr_5b5b_auc"] == "45.2%"
    assert keys["mrcr_256k_giga_5b5b"] == "N/A"
    assert keys["vllm_version_latest"] == "v0.36+"
    assert keys["gigakv_version"] == "0.5.4"

    # (c-bis) `#208` P0-3: Non-destructive atomic `fill_or_check_docs`: NEVER partially overwrite on missing key
    doc_p = tmp_path / "sample_doc.md"
    orig_txt = "ok=[FILL_FROM_JSON:gigakv_version] bad=[FILL_FROM_JSON:does_not_exist]\n"
    doc_p.write_text(orig_txt, encoding="utf-8")
    n_rep, missing = plotter.fill_or_check_docs([doc_p], keys, check_only=False)
    assert n_rep == 0 and any("does_not_exist" in m for m in missing)
    assert doc_p.read_text(encoding="utf-8") == orig_txt

    # Real Stage-0+1+2 schema (missing 256k bucket & tq_4bit_nc KLD) MUST pass `--check` on launch docs
    real_mock = plotter.generate_synthetic_mock_summary()
    real_mock["synthetic_mock"] = False
    for arm_entry in real_mock["accuracy"]["mrcr"].values():
        arm_entry.pop("256k", None)
    real_mock["accuracy"]["kld_8k"].pop("turboquant_4bit_nc", None)
    real_mock["meta"].pop("vllm_version_latest", None)
    real_keys = plotter.build_fill_keys(real_mock)
    launch_docs = [
        p
        for p in (
            REPO_ROOT / "docs" / "LAUNCH_BLOG.md",
            REPO_ROOT / "docs" / "LAUNCH_POSTS.md",
            REPO_ROOT / "docs" / "README_LAUNCH_TEMPLATE.md",
        )
        if p.is_file()
    ]
    if launch_docs:
        _, miss_launch = plotter.fill_or_check_docs(launch_docs, real_keys, check_only=True)
        assert miss_launch == [], f"Missing keys on real Stage 0+1+2 schema: {miss_launch}"

    # (d) Box 1/2/3 standalone JSON ingestion (`mrcr_256k.json`, `llama70b_kld_8k.json`, `thinking_neyman_bplus/`)
    b3 = tmp_path / "box3"
    b3.mkdir()
    (b3 / "mrcr_256k.json").write_text(
        json.dumps({"arms": {"auto": {"auc": 0.46}, "giga_5b5b": {"auc": 0.455}}}),
        encoding="utf-8",
    )
    (b3 / "llama70b_kld_8k.json").write_text(
        json.dumps({"kld_8k": {"fp8": {"kld": 0.0045}, "giga_5b5b": {"kld": 0.0028}}}),
        encoding="utf-8",
    )
    t_res = b3 / "thinking_neyman_bplus" / "giga_4b4b" / "aime25_r0" / "sub"
    t_res.mkdir(parents=True)
    (t_res / "results_0.json").write_text(
        json.dumps({"results": {"aime25": {"exact_match,none": 0.66}}}),
        encoding="utf-8",
    )
    agg_b3 = plotter.aggregate_results_dir(b3)
    assert agg_b3["accuracy"]["mrcr"]["giga_5b5b"]["auc"] == pytest.approx(0.455)
    assert agg_b3["accuracy"]["kld_8k"]["giga_5b5b"]["kld"] == pytest.approx(0.0028)
    assert agg_b3["accuracy"]["reasoning"]["giga_4b4b"]["aime25"] == pytest.approx(0.66)
    if has_mpl:
        acc_png = tmp_path / "acc_box3.png"
        assert plotter.plot_hero_accuracy(agg_b3, acc_png) == acc_png
        assert acc_png.is_file() and acc_png.stat().st_size > 10_000


# ---------------------------------------------------------------------------
# 7. `#174` P0-1..P0-5 & P1-3: Benchmark scripts & Colab notebook contracts
# ---------------------------------------------------------------------------


def test_benchmark_scripts_and_notebook_contracts(monkeypatch, tmp_path):
    # (a) Mechanistic Stage-0 FP8-MMA dispatch contract (`111e179`: m_act>=32 or GIGAKV_FP8_MMA=1)
    monkeypatch.delenv("GIGAKV_FP8_MMA", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_FP8_MMA", raising=False)
    monkeypatch.delenv("GIGAKV_DISABLE_FP8_MMA", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DISABLE_FP8_MMA", raising=False)
    p4 = get_manifold_preset("giga_4b4b")
    p5 = get_manifold_preset("giga_5b5b")
    assert _should_use_fp8_mma(p4, torch.device("cpu"), tile_t=64, m_act=8, supports_fp8_hw=True) is False
    assert _should_use_fp8_mma(p4, torch.device("cpu"), tile_t=64, m_act=32, supports_fp8_hw=True) is True
    monkeypatch.setenv("GIGAKV_FP8_MMA", "1")
    assert _should_use_fp8_mma(p4, torch.device("cpu"), tile_t=64, m_act=8, supports_fp8_hw=True) is True
    monkeypatch.delenv("GIGAKV_FP8_MMA", raising=False)
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "0")
    assert _should_use_fp8_mma(p5, torch.device("cpu"), tile_t=64, m_act=8, supports_fp8_hw=True) is False
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "1")
    assert _should_use_fp8_mma(p5, torch.device("cpu"), tile_t=64, m_act=8, supports_fp8_hw=True) is True

    # (b) `bash -n` syntax validation on all 5 benchmark scripts
    shell_scripts = [
        BENCH_DIR / "repro_redhat.sh",
        BOXES_DIR / "run_box1_h100.sh",
        BOXES_DIR / "run_box2_pro6000_70b.sh",
        BOXES_DIR / "run_box3_pro6000_acc.sh",
        BOXES_DIR / "run_box4_l40s_yeasah.sh",
    ]
    for sh in shell_scripts:
        p = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        assert p.returncode == 0, f"bash -n failed on {sh}: {p.stderr}"

    # (c) Every `bench latency` & `bench throughput` call has `--max-model-len`;
    #     every `bench serve` call has `--seed`, `--ignore-eos`, `--temperature`;
    #     NO benchmark runner enables `--enable-prefix-caching` on `vllm serve`
    for sh in shell_scripts:
        txt = sh.read_text(encoding="utf-8")
        assert "--enable-prefix-caching" not in txt, f"{sh.name} still passes --enable-prefix-caching"
        # Check every multiline `bench latency` and `bench throughput` block
        for m in re.finditer(r"bench\s+(latency|throughput)\b(?:[^\n\\]|\\\n)*", txt):
            line_start = txt.rfind("\n", 0, m.start()) + 1
            full_block = txt[line_start : m.end()]
            if "[DRY-RUN]" in full_block:
                continue
            assert "--max-model-len" in full_block, f"{sh.name} missing --max-model-len in: {full_block}"
        for m in re.finditer(r"bench\s+serve\b(?:[^\n\\]|\\\n)*", txt):
            line_start = txt.rfind("\n", 0, m.start()) + 1
            full_block = txt[line_start : m.end()]
            if "[DRY-RUN]" in full_block:
                continue
            for flag in ("--seed", "--ignore-eos", "--temperature"):
                assert flag in full_block, f"{sh.name} missing {flag} in bench serve: {full_block}"

    # (d) Colab notebook JSON + AST parse + zero `--repeats` + `--max-model-len` + `#208` P0-1/P0-2/P0-3
    nb = json.loads((BENCH_DIR / "colab_h100_repro.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 3
    all_nb_code = "\n".join(code_cells)
    for idx, src in enumerate(code_cells):
        ast.parse(src, filename=f"colab_cell_{idx}.py")
    assert '"--repeats"' not in all_nb_code
    assert '"lm-eval[vllm]"' not in all_nb_code
    assert "vllm_constraint.txt" in code_cells[2]
    assert 'f"{v_rh} (6ec9bbec3)"' not in code_cells[0]
    assert "INSTALL_FROM_REPO = True" in code_cells[0]
    assert '"--no-enable-prefix-caching"' in all_nb_code
    assert '"--ignore-eos"' in all_nb_code
    assert '"--temperature"' in all_nb_code
    assert '"--seed"' in all_nb_code
    assert "docs/LAUNCH_BLOG.md docs/LAUNCH_POSTS.md docs/README_LAUNCH_TEMPLATE.md" in code_cells[2]
    # All bench latency/throughput command lists in Colab notebook pass `--max-model-len`
    assert all_nb_code.count('"--max-model-len"') >= 5

    # `#208` P0-2: baseline arms explicitly unset container-baked `GIGAKV_PROFILE`
    rh_txt = (BENCH_DIR / "repro_redhat.sh").read_text(encoding="utf-8")
    assert "-u GIGAKV_PROFILE -u MANIFOLD_KV_PROFILE" in rh_txt
    assert "track_meta.json" in rh_txt
    assert '"${L4_DEBUG_MODE}" "${IS_LATEST}" "${OVERWRITE}"' in rh_txt

    # (e) Box 1 Stage-0 check no longer asserts m_act=8 is True without GIGAKV_FP8_MMA=1
    b1_txt = (BOXES_DIR / "run_box1_h100.sh").read_text(encoding="utf-8")
    assert "assert _should_use_fp8_mma(p4, dev, tile_t=64, m_act=8) is False" in b1_txt
    assert "assert _should_use_fp8_mma(p4, dev, tile_t=64, m_act=32) is True" in b1_txt
    assert "ACTIVE_SERVER_PID" in b1_txt

    # (f) Box 3 MRCR chat-template parsing + max_tokens >= 1024 + globstar/find + baseline env cleanup
    b3_txt = (BOXES_DIR / "run_box3_pro6000_acc.sh").read_text(encoding="utf-8")
    assert "apply_chat_template" in b3_txt
    assert "max_tokens=2048" in b3_txt
    assert "shopt -s globstar" in b3_txt
    assert "os.environ.pop(_k, None)" in b3_txt
    assert "-u GIGAKV_PROFILE -u MANIFOLD_KV_PROFILE" in b3_txt
    assert b3_txt.count("env.pop(_k, None)") >= 1

    # (g) Box 4 installs `lm-eval` BEFORE `command -v lm_eval` + baseline arm env cleanup
    b4_txt = (BOXES_DIR / "run_box4_l40s_yeasah.sh").read_text(encoding="utf-8")
    assert b4_txt.index("pip install -q hf_transfer lm-eval datasets") < b4_txt.index('LM_EVAL_BIN="$(command -v lm_eval)"')
    assert "env.pop(_k, None)" in b4_txt

    # (h) Live subprocess tests: `repro_redhat.sh --dry-run` (incl. `vllm-0.36.0`), Box 2 & Box 4 HF_TOKEN gate
    p_rh = subprocess.run(
        ["bash", str(BENCH_DIR / "repro_redhat.sh"), "--dry-run", "--vllm-tag", "vllm-0.36.0", "--stage", "1", "--out-dir", str(tmp_path / "rh36")],
        capture_output=True,
        text=True,
    )
    assert p_rh.returncode == 0, p_rh.stderr
    assert "turboquant_4bit_nc" not in p_rh.stdout
    assert "giga_5b5b" in p_rh.stdout and "giga_4b4b" in p_rh.stdout

    # Verify Box 2 and Box 4 fail fast when HF_TOKEN is missing (no venv / GPU burn)
    iso_home = tmp_path / "empty_home"
    iso_home.mkdir()
    iso_env = {"HOME": str(iso_home), "WORK_ROOT": str(iso_home / "work"), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    for box_sh in (BOXES_DIR / "run_box2_pro6000_70b.sh", BOXES_DIR / "run_box4_l40s_yeasah.sh"):
        p_tok = subprocess.run(["bash", str(box_sh), str(tmp_path / box_sh.stem)], env=iso_env, capture_output=True, text=True)
        assert p_tok.returncode == 1
        assert "HF_TOKEN" in p_tok.stdout or "HF_TOKEN" in p_tok.stderr

    # Verify `benchmarks/README.md` bumped from `>=0.5.2` to `>=0.5.4`
    assert ">=0.5.4" in (BENCH_DIR / "README.md").read_text(encoding="utf-8")
    assert ">=0.5.2" not in (BENCH_DIR / "README.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 8. `#214` P0-1 (Ray env propagation), `#214` P1-2 (TP*PP budget), `#174`/`#208` Dockerfile
# ---------------------------------------------------------------------------


def test_serve_ray_env_prefixes_tp_pp_scaling_and_dockerfile(monkeypatch, capsys):
    _clean_gigakv_env(monkeypatch)
    monkeypatch.setenv("VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", "CUSTOM_PREFIX_")

    fake_ray_env = types.ModuleType("vllm.ray.ray_env")
    fake_ray_env.DEFAULT_ENV_VAR_PREFIXES = {"VLLM_", "NCCL_"}
    for pkg in ("vllm", "vllm.ray"):
        m = types.ModuleType(pkg)
        m.__path__ = []
        monkeypatch.setitem(sys.modules, pkg, m)
    monkeypatch.setitem(sys.modules, "vllm.ray.ray_env", fake_ray_env)

    seen_env: dict[str, str] = {}
    fake_cli = types.ModuleType("vllm.entrypoints.cli.main")

    def _fake_cli_main(argv):
        seen_env["ray_extra"] = os.environ.get("VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", "")
        return 0

    fake_cli.main = _fake_cli_main
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", fake_cli)
    monkeypatch.setattr(serve, "have_vllm", lambda: True)
    monkeypatch.setattr(serve, "_default_kv_budget_gib", lambda explicit: 16.0 if explicit is None else float(explicit))

    # `#214` P0-1: `_launch()` preserves CUSTOM_PREFIX_ and appends GIGAKV_, MANIFOLD_KV, GIGA_KV
    assert serve.main(["Qwen/Qwen3-8B", "--kv-cache-dtype", "giga_5b5b"]) == 0
    parts = seen_env["ray_extra"].split(",")
    assert parts[0] == "CUSTOM_PREFIX_"
    for pref in ("GIGAKV_", "MANIFOLD_KV", "GIGA_KV"):
        assert pref in parts
        assert pref in fake_ray_env.DEFAULT_ENV_VAR_PREFIXES

    # Idempotent: calling again does not duplicate prefixes
    assert serve._ensure_ray_env_var_prefixes(os.environ).split(",").count("GIGAKV_") == 1

    # `#214` P1-2: `-tp 8 -pp 2` scales 16 GiB/GPU -> 256.0 GiB cluster KV budget
    assert serve._extract_tp_from_passthrough(["-tp", "8", "-pp", "2"]) == 8
    assert serve._extract_pp_from_passthrough(["-tp", "8", "-pp", "2"]) == 2
    assert serve._extract_pp_from_passthrough(["--pipeline-parallel-size=4"]) == 4
    monkeypatch.setattr(serve, "have_vllm", lambda: False)
    _ = capsys.readouterr()
    assert serve.main(["--dry-run", "--profile", "enterprise", "Qwen/Qwen3-8B", "-tp", "8", "-pp", "2"]) == 0
    out_tp_pp = capsys.readouterr().out
    assert "KV budget=256.0 GiB" in out_tp_pp

    # Explicit `--kv-budget-gib 40` is NOT multiplied by tp*pp
    assert serve.main(["--dry-run", "--profile", "enterprise", "--kv-budget-gib", "40", "Qwen/Qwen3-8B", "-tp", "8", "-pp", "2"]) == 0
    assert "KV budget=40.0 GiB" in capsys.readouterr().out

    # `#174` P1-3 & `#208` P0-2: Dockerfile checks
    df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS vllm-0.36.0" in df and "AS vllm-latest" in df
    assert '--index-url "https://wheels.vllm.ai/${VLLM_REDHAT_COMMIT}"' in df
    assert '"vllm<0.21"' in df
    assert "--no-deps" in df and "[vllm]" not in df
    assert "cd /tmp &&" in df and "'/opt/gigakv/' not in gigakv.__file__" in df
    assert "gigakv.register(force=True)" in df
    assert '-v "$PWD/results:/opt/gigakv/results"' in df
    assert "ENV GIGAKV_PROFILE=enterprise" not in df


# ---------------------------------------------------------------------------
# 9. `#269` P1-5 (AST env zero-drift), `#264` P1-2 (ROCm + ARM64 GB10 VRAM),
#    `#279` P2-1 (GDN/Mamba + Gemma-4 geometry), `#257` P2-1 (_launch error),
#    `#264` P1-3 (ROCm/ARM64 benchmarks, Dockerfile TARGETARCH, pyproject extras)
# ---------------------------------------------------------------------------


def test_serve_known_env_vars_ast_zero_drift(monkeypatch, capsys):
    prefixes = ("GIGAKV_", "VLLM_MANIFOLD_", "MANIFOLD_KV_")
    exact_special = {"GIGA_KV", "MANIFOLD_KV"}
    env_pat = re.compile(r"^[A-Z0-9_]+$")

    def _is_env_lit(s: str) -> bool:
        return (s.startswith(prefixes) or s in exact_special) and bool(env_pat.fullmatch(s)) and not s.endswith("_")

    discovered: set[str] = set()
    for py_path in sorted((REPO_ROOT / "gigakv").glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        doc_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    doc_ids.add(id(node.body[0].value))

        def _walk(n: ast.AST) -> None:
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if any(
                    isinstance(t, ast.Name) and t.id in ("_KNOWN_GIGAKV_ENV_VARS", "KNOWN_ENV_VARS")
                    for t in targets
                ):
                    return
            if id(n) in doc_ids:
                return
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and _is_env_lit(n.value):
                discovered.add(n.value)
            for child in ast.iter_child_nodes(n):
                _walk(child)

        _walk(tree)

    known = set(serve._KNOWN_GIGAKV_ENV_VARS)
    plugin_known = set(plugin.KNOWN_ENV_VARS)
    missing = sorted(discovered - known)
    phantoms = sorted(known - discovered)
    assert missing == [], f"Real gigakv/*.py env vars missing from serve._KNOWN_GIGAKV_ENV_VARS: {missing}"
    assert phantoms == [], f"Unread phantom env vars in serve._KNOWN_GIGAKV_ENV_VARS: {phantoms}"
    assert known == plugin_known, (
        f"Drift between serve._KNOWN_GIGAKV_ENV_VARS and plugin.KNOWN_ENV_VARS: "
        f"only_serve={sorted(known - plugin_known)}, only_plugin={sorted(plugin_known - known)}"
    )

    # Verify the 8 real vars emit zero warnings and the old typo suggests the real var
    real_eight = {
        "VLLM_MANIFOLD_LOCAL_TAIL_SLOTS": "64",
        "VLLM_MANIFOLD_VALUE_SCALE": "auto",
        "VLLM_MANIFOLD_TAIL_DTYPE": "bf16",
        "VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS": "2048",
        "VLLM_MANIFOLD_CUDAGRAPH_NEVER": "0",
        "MANIFOLD_KV_SKIP_L0_FORCE_HYBRID": "1",
        "VLLM_MANIFOLD_SINK_SLOTS": "32",
        "VLLM_MANIFOLD_SINK_MAP_CAP": "64",
    }
    serve._warn_unknown_env_vars(real_eight)
    assert capsys.readouterr().err == ""

    serve._warn_unknown_env_vars({"VLLM_MANIFOLD_LOCAL_TAIL_MAX_SLOTS": "64"})
    err = capsys.readouterr().err
    assert "VLLM_MANIFOLD_LOCAL_TAIL_MAX_SLOTS" in err
    assert "VLLM_MANIFOLD_LOCAL_TAIL_SLOTS" in err


def test_serve_rocm_amdsmi_drm_and_arm64_unified_mem_vram_probe(monkeypatch, tmp_path):
    # (a) AMD ROCm DRM sysfs fallback (pynvml & amdsmi absent, 0x1002 vendor, 192 GiB & 288 GiB)
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setitem(sys.modules, "amdsmi", None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)

    fake_drm = tmp_path / "drm"
    # Non-AMD card0 (Intel) must be ignored by ROCm probe
    (fake_drm / "card0" / "device").mkdir(parents=True)
    (fake_drm / "card0" / "device" / "vendor").write_text("0x8086\n", encoding="utf-8")
    (fake_drm / "card0" / "device" / "mem_info_vram_total").write_text(str(24 * 1024**3), encoding="utf-8")
    # AMD card1: 192 GiB MI300X (no mem_info_vram_used file)
    (fake_drm / "card1" / "device").mkdir(parents=True)
    (fake_drm / "card1" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
    (fake_drm / "card1" / "device" / "mem_info_vram_total").write_text(str(192 * 1024**3), encoding="utf-8")
    # AMD card2: 288 GiB MI355X with 32 GiB used -> 256 GiB avail
    (fake_drm / "card2" / "device").mkdir(parents=True)
    (fake_drm / "card2" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
    (fake_drm / "card2" / "device" / "mem_info_vram_total").write_text(str(288 * 1024**3), encoding="utf-8")
    (fake_drm / "card2" / "device" / "mem_info_vram_used").write_text(str(32 * 1024**3), encoding="utf-8")
    # Connector symlink-like dir with '-' must be ignored
    (fake_drm / "card1-DP-1").mkdir()

    monkeypatch.setattr(serve, "_DRM_ROOT", fake_drm)
    assert serve._default_kv_budget_gib(None) == 144.0

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert serve._default_kv_budget_gib(None) == 192.0
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")

    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,0")
    assert serve._default_kv_budget_gib(None) == 192.0
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")

    # Corrupted used > total falls back to total safely
    (fake_drm / "card2" / "device" / "mem_info_vram_used").write_text(str(999 * 1024**3), encoding="utf-8")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert serve._default_kv_budget_gib(None) == 216.0
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")

    # (b) amdsmi path preferred over sysfs and cleanly shuts down
    amdsmi_events: list[str] = []

    class _FakeAmdSmi:
        class AmdSmiMemoryType:
            VRAM = 0

        @staticmethod
        def amdsmi_init():
            amdsmi_events.append("init")

        @staticmethod
        def amdsmi_shut_down():
            amdsmi_events.append("shutdown")

        @staticmethod
        def amdsmi_get_processor_handles():
            return ["h0", "h1"]

        @staticmethod
        def amdsmi_get_gpu_memory_total(handle, mem_type):
            return (256 if handle == "h1" else 192) * (1024**3)

        @staticmethod
        def amdsmi_get_gpu_memory_usage(handle, mem_type):
            return 64 * (1024**3) if handle == "h1" else 0

    monkeypatch.setitem(sys.modules, "amdsmi", _FakeAmdSmi)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert serve._default_kv_budget_gib(None) == 144.0  # 0.75 * (256 - 64)
    assert amdsmi_events == ["init", "shutdown"]
    monkeypatch.setitem(sys.modules, "amdsmi", None)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")

    # (c) ARM64 Grace-Blackwell GB10 / DGX Spark unified memory: nvmlDeviceGetMemoryInfo raises NVMLError
    nvml_events: list[str] = []

    class _FakeNVMLError(Exception):
        pass

    class _FakeGB10NVML:
        NVMLError = _FakeNVMLError

        @staticmethod
        def nvmlInit():
            nvml_events.append("init")

        @staticmethod
        def nvmlShutdown():
            nvml_events.append("shutdown")

        @staticmethod
        def nvmlDeviceGetHandleByIndex(idx):
            return ("gb10", idx)

        @staticmethod
        def nvmlDeviceGetMemoryInfo(handle):
            raise _FakeNVMLError("Not Supported")

    monkeypatch.setitem(sys.modules, "pynvml", _FakeGB10NVML)
    monkeypatch.setattr(serve, "_DRM_ROOT", tmp_path / "no_drm")

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__path__ = []
    fake_vllm_utils = types.ModuleType("vllm.utils")
    fake_vllm_utils.__path__ = []
    fake_plat_utils = types.ModuleType("vllm.utils.platform_utils")
    fake_plat_utils.cuda_get_device_properties = lambda dev_id, attrs: (128 * (1024**3),)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.utils", fake_vllm_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.platform_utils", fake_plat_utils)

    assert serve._default_kv_budget_gib(None) == 96.0
    assert nvml_events == ["init", "shutdown"]

    # (d) Fallback to /proc/meminfo on aarch64 when vllm.utils.platform_utils is absent
    monkeypatch.setitem(sys.modules, "vllm.utils.platform_utils", None)
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text(
        "MemTotal:       134217728 kB\nMemFree:         1000000 kB\nMemAvailable:   134217728 kB\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(serve, "_PROC_MEMINFO", fake_meminfo)
    monkeypatch.setattr(serve.platform, "machine", lambda: "aarch64")
    assert serve._default_kv_budget_gib(None) == 96.0

    # (e) Adversarial: x86_64 must NOT read host /proc/meminfo on discrete NVML error
    monkeypatch.setattr(serve.platform, "machine", lambda: "x86_64")
    assert serve._default_kv_budget_gib(None) == 16.0


def test_serve_model_kv_geometry_hybrid_gdn_mamba_and_gemma4(tmp_path):
    # Qwen3.5-35B-A3B: 30 GDN linear_attention + 10 full_attention
    q35_dir = tmp_path / "qwen35_35b_a3b"
    q35_dir.mkdir()
    (q35_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "layer_types": (["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10),
            }
        ),
        encoding="utf-8",
    )
    assert serve._probe_model_kv_geometry(str(q35_dir)) == (10, 2, 256)
    d_q35 = serve._probe_model_kv_geometry_detail(str(q35_dir))
    assert d_q35["num_non_kv_layers"] == 30
    assert d_q35["num_full_attn_layers"] == 10
    assert d_q35["num_swa_layers"] == 0

    # Gemma-4-31B: 50 SWA (Hk=16, D=256) + 10 Global (Hk=4, D=512)
    g4_dir = tmp_path / "gemma4_31b"
    g4_dir.mkdir()
    (g4_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma4",
                "text_config": {
                    "num_hidden_layers": 60,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 16,
                    "head_dim": 256,
                    "num_global_key_value_heads": 4,
                    "global_head_dim": 512,
                    "sliding_window": 1024,
                    "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 10,
                },
            }
        ),
        encoding="utf-8",
    )
    assert serve._probe_model_kv_geometry(str(g4_dir)) == (10, 4, 512)
    d_g4 = serve._probe_model_kv_geometry_detail(str(g4_dir))
    assert d_g4["num_full_attn_layers"] == 10
    assert d_g4["num_swa_layers"] == 50
    assert d_g4["global_kv_heads"] == 4 and d_g4["global_head_dim"] == 512
    assert d_g4["swa_kv_heads"] == 16 and d_g4["swa_head_dim"] == 256

    # Nemotron-H hybrid_override_pattern
    nem_dir = tmp_path / "nemotron_h"
    nem_dir.mkdir()
    (nem_dir / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 12,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "hybrid_override_pattern": "M-M-M*-M-M-M*-",
            }
        ),
        encoding="utf-8",
    )
    assert serve._probe_model_kv_geometry(str(nem_dir)) == (2, 8, 128)

    # Adversarial: all-mamba degenerate layer_types & list-valued num_key_value_heads never crash or return 0
    deg_dir = tmp_path / "deg_mamba"
    deg_dir.mkdir()
    (deg_dir / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 8,
                "num_attention_heads": 16,
                "num_key_value_heads": [8, 4, 4, 2],
                "head_dim": 128,
                "layer_types": ["mamba"] * 8,
            }
        ),
        encoding="utf-8",
    )
    n_l, n_k, hd = serve._probe_model_kv_geometry(str(deg_dir))
    assert n_l == 8 and n_k > 0 and hd == 128


def test_serve_launch_narrows_import_exception_to_modulenotfounderror(monkeypatch, capsys):
    _clean_gigakv_env(monkeypatch)
    import importlib

    real_import_module = importlib.import_module

    # (a) Broken installed vLLM raising ImportError (e.g. missing CUDA .so) MUST surface loudly
    def _broken_so_import(name, *a, **kw):
        if name == "vllm.entrypoints.cli.main":
            raise ImportError("libcuda.so.1: cannot open shared object file")
        return real_import_module(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", _broken_so_import)
    monkeypatch.setattr(serve.shutil, "which", lambda _cmd: None)
    with pytest.raises(ImportError, match="libcuda.so.1"):
        serve._launch(["serve", "Qwen/Qwen3-8B", "--kv-cache-dtype", "giga_5b5b"], "giga_5b5b")

    # (b) Transitive missing dependency inside installed vLLM MUST surface loudly
    def _broken_dep_import(name, *a, **kw):
        if name == "vllm.entrypoints.cli.main":
            raise ModuleNotFoundError("No module named 'broken_plugin_dep'", name="broken_plugin_dep")
        return real_import_module(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", _broken_dep_import)
    with pytest.raises(ModuleNotFoundError, match="broken_plugin_dep"):
        serve._launch(["serve", "Qwen/Qwen3-8B", "--kv-cache-dtype", "giga_5b5b"], "giga_5b5b")

    # (c) Missing vLLM itself prints INSTALL_HINT and exits 2 cleanly
    def _missing_vllm_import(name, *a, **kw):
        if name == "vllm.entrypoints.cli.main":
            raise ModuleNotFoundError("No module named 'vllm'", name="vllm")
        return real_import_module(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", _missing_vllm_import)
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints", None)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli", None)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", None)
    rc = serve._launch(["serve", "Qwen/Qwen3-8B", "--kv-cache-dtype", "giga_5b5b"], "giga_5b5b")
    assert rc == 2
    assert "pip install" in capsys.readouterr().err


def test_rocm_arm64_portability_benchmarks_dockerfile_pyproject():
    import tomllib

    # (a) repro_redhat.sh backend regex matches FA2/FA3/FA4/ROCM_AITER_FA/ROCM_AITER_UNIFIED_ATTN/ROCM_ATTN
    rh_txt = (BENCH_DIR / "repro_redhat.sh").read_text(encoding="utf-8")
    m_re = re.search(r'be\s*=\s*re\.search\(r"([^"]+)"', rh_txt)
    assert m_re is not None, "backend regex not found in repro_redhat.sh"
    be_pat = re.compile(m_re.group(1))
    for backend_name in (
        "FLASH_ATTN",
        "FA2",
        "FA3",
        "FA4",
        "FLASHINFER",
        "TRITON_ATTN",
        "ROCM_AITER_FA",
        "ROCM_AITER_UNIFIED_ATTN",
        "ROCM_ATTN",
    ):
        assert be_pat.search(f"Using {backend_name} backend") is not None, backend_name

    # (b) repro_redhat.sh GPU probe checks torch.version.hip BEFORE sm_89/sm_90 (MI250X gfx90a != sm_90)
    assert 'getattr(torch.version, "hip", None)' in rh_txt
    probe_m = re.search(r"read -r GPU_COUNT GPU_SM GPU_IS_ROCM GPU_ARCH GPU_NAME < <\(python3 - <<'PY'\n(.*?)\nPY", rh_txt, re.S)
    assert probe_m is not None
    # Simulate AMD MI250X (gfx90a, capability (9, 0)) against repro_redhat.sh probe code
    sim_code = (
        "import sys, types\n"
        "fake_torch = types.ModuleType('torch')\n"
        "fake_torch.version = types.SimpleNamespace(hip='6.3.42131')\n"
        "fake_torch.cuda = types.SimpleNamespace(\n"
        "    is_available=lambda: True,\n"
        "    device_count=lambda: 1,\n"
        "    get_device_capability=lambda i: (9, 0),\n"
        "    get_device_name=lambda i: 'AMD Instinct MI250X',\n"
        "    get_device_properties=lambda i: types.SimpleNamespace(gcnArchName='gfx90a:sramecc+:xnack-'),\n"
        ")\n"
        "sys.modules['torch'] = fake_torch\n"
        + probe_m.group(1)
    )
    p_sim = subprocess.run([sys.executable, "-c", sim_code], capture_output=True, text=True)
    assert p_sim.returncode == 0, p_sim.stderr
    parts = p_sim.stdout.strip().split()
    assert parts[:4] == ["1", "0", "1", "gfx90a"], f"MI250X misclassified: {parts}"

    # (c) run_box1_h100.sh rejects torch.version.hip != None even when capability is (9, 0)
    b1_txt = (BOXES_DIR / "run_box1_h100.sh").read_text(encoding="utf-8")
    assert 'assert getattr(torch.version, "hip", None) is None' in b1_txt
    assert b1_txt.index('getattr(torch.version, "hip", None)') < b1_txt.index("assert (maj, min_) >= (8, 9)")

    # (d) Dynamic platform FP8 max via torch.finfo(fp8_dt).max in repro_redhat + boxes 1-3
    for sh_path in (
        BENCH_DIR / "repro_redhat.sh",
        BOXES_DIR / "run_box1_h100.sh",
        BOXES_DIR / "run_box2_pro6000_70b.sh",
        BOXES_DIR / "run_box3_pro6000_acc.sh",
    ):
        txt = sh_path.read_text(encoding="utf-8")
        assert "torch.finfo(fp8_dt).max" in txt, f"{sh_path.name} missing dynamic finfo(fp8_dt).max"
        assert "448.0" not in txt and "clamp(-448, 448)" not in txt, f"{sh_path.name} still hardcodes 448"

    # (e) Dockerfile guards arm64/aarch64 and ROCm on INSTALL_VLLM_COMMIT=1 with ARG TARGETARCH
    df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "ARG TARGETARCH" in df
    assert '"${ARCH}" = "arm64"' in df and '"${ARCH}" = "aarch64"' in df
    assert "/opt/rocm" in df and "vllm/vllm-openai-rocm" in df

    # (f) pyproject.toml scopes nvidia-ml-py out of vendor-neutral [bench] into platform-marked [nvidia]
    pp = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    opt_deps = pp["project"]["optional-dependencies"]
    assert not any("nvidia-ml-py" in d for d in opt_deps["bench"]), opt_deps["bench"]
    assert any("nvidia-ml-py" in d and "sys_platform" in d for d in opt_deps["nvidia"]), opt_deps["nvidia"]
    assert any("amdsmi" in d and "sys_platform" in d for d in opt_deps["rocm"]), opt_deps["rocm"]


def test_gigakv_preset_delegates_to_layout_get_preset():
    """#338 P1 (#6b): `gigakv.preset()` delegates directly to `layout.get_preset()`."""
    import gigakv.layout as layout
    import manifold_kv

    assert gigakv.preset() == layout.get_preset(gigakv.DEFAULT_PRESET)
    for alias in (
        "giga_5b4b",
        "gkv_5b4b",
        "manifold_5b4b",
        "mkv_5b4b",
        "manifold_5b5b",
        "mkv-5b5b",
        "GKV-4B4B",
        "manifold-kv_4b2b",
        "giga_5b5b",
    ):
        expected = layout.get_preset(alias)
        assert gigakv.preset(alias) == expected, alias
        assert manifold_kv.preset(alias) == expected, alias

    assert "_get_preset" not in dir(gigakv)
    with pytest.raises(ValueError):
        gigakv.preset("nonexistent_preset_xyz")



