"""Tests for the packaging layer: the vLLM out-of-tree plugin, the serve launcher
and the shipped distribution metadata.

None of these require vLLM: every vLLM-facing path is exercised with a stub module
tree injected into ``sys.modules``, and the "no vLLM installed" path is exercised
by hiding the real module.  Run with::

    pytest -q tests/test_plugin.py
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import manifold_kv
import manifold_kv.plugin as plugin
import manifold_kv.serve as serve
import manifold_kv.vllm_backend as vllm_backend
from manifold_kv.layout import PRESETS

REPO_ROOT = Path(__file__).resolve().parents[1]

ALL_DTYPES = tuple(PRESETS)
HEADLINE = "manifold_4b2b"
DEFAULT_HEADLINE = "giga_5b5b"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def hide_vllm(monkeypatch):
    """Make vLLM unimportable for the duration of a test."""
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setattr(plugin, "HAVE_VLLM", False)
    monkeypatch.setattr(vllm_backend, "HAVE_VLLM", False)
    plugin.reset_registration()


def install_fake_vllm(monkeypatch, hook_style="two_arg", with_hook=True):
    """Inject a minimal fake ``vllm`` package into ``sys.modules``.

    Returns a dict the test can inspect: ``captured`` (dtype -> handler),
    ``calls`` (raw hook calls) and ``str_map`` (the dtype table vLLM validates
    ``--kv-cache-dtype`` against).
    """
    state = {"captured": {}, "calls": [], "str_map": {}}

    def make_pkg(name):
        mod = types.ModuleType(name)
        mod.__path__ = []  # mark as a package so submodule imports look plausible
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    vllm = make_pkg("vllm")
    config = make_pkg("vllm.config")
    utils = make_pkg("vllm.utils")
    vllm.config = config
    vllm.utils = utils

    state["str_map"] = {"auto": torch.bfloat16, "fp8": torch.uint8}
    utils.STR_DTYPE_TO_TORCH_DTYPE = state["str_map"]

    if with_hook:
        cache = make_pkg("vllm.config.cache")
        config.cache = cache
        cache.KVQuantMode = types.SimpleNamespace(CUSTOM="CUSTOM")

        if hook_style == "two_arg":

            def register_kv_cache_dtype(name, handler, *args, **kwargs):
                state["calls"].append((name, handler))
                state["captured"][name] = handler

        elif hook_style == "decorator":

            def register_kv_cache_dtype(name, *args, **kwargs):
                state["calls"].append((name,))

                def _decorate(handler):
                    state["captured"][name] = handler
                    return handler

                return _decorate

        elif hook_style == "handler_only":

            def register_kv_cache_dtype(handler, *args, **kwargs):
                state["calls"].append((handler,))
                state["captured"][handler.dtype] = handler

        else:  # pragma: no cover - guards against typos
            raise AssertionError(hook_style)

        cache.register_kv_cache_dtype = register_kv_cache_dtype

    monkeypatch.setattr(plugin, "HAVE_VLLM", True)
    monkeypatch.setattr(vllm_backend, "HAVE_VLLM", True)
    plugin.reset_registration()
    return state


# ---------------------------------------------------------------------------
# 1. import + no-op without vLLM
# ---------------------------------------------------------------------------
def test_plugin_imports_and_noops_without_vllm(monkeypatch):
    hide_vllm(monkeypatch)
    # A fresh import must not raise even though vllm is unimportable.
    fresh = importlib.reload(plugin)

    result = fresh.register(force=True)
    assert result.vllm_available is False
    assert result.registered == ()
    assert result.ok is False
    assert bool(result) is False
    assert "vllm is not installed" in result.reason.lower()
    assert "pip install" in result.reason
    assert fresh.registered_dtypes() == ()
    # The local registry still describes every shipped preset.
    assert tuple(fresh.handlers()) == ALL_DTYPES


def test_package_import_does_not_pull_vllm():
    code = (
        "import sys, manifold_kv, manifold_kv.plugin as p, manifold_kv.serve\n"
        "print('vllm-imported' if 'vllm' in sys.modules else 'vllm-absent')\n"
        "print(p.handlers()['manifold_4b2b'].bytes_per_head_per_token())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[0] == "vllm-absent"
    assert float(proc.stdout.splitlines()[1]) == pytest.approx(108.0)


def test_register_is_idempotent(monkeypatch):
    install_fake_vllm(monkeypatch)
    first = plugin.register(force=True)
    second = plugin.register()
    assert first == second
    assert plugin.registered_dtypes() == ALL_DTYPES


# ---------------------------------------------------------------------------
# 2. registry contents
# ---------------------------------------------------------------------------
def test_registry_contents():
    registry = plugin.handlers()
    assert tuple(registry) == ALL_DTYPES
    assert len(registry) == len(PRESETS) >= 9
    for name, handler in registry.items():
        assert handler.dtype == name
        assert handler.cfg is PRESETS[name]
        # what vLLM asks of a custom kv_cache_dtype
        assert handler.is_quantized() is True
        assert handler.torch_dtype() is torch.uint8
        assert vllm_backend.PACKED_TORCH_DTYPE is torch.uint8

    # symmetric and asymmetric presets, including the headline one
    assert {"manifold_2b2b", "manifold_4b2b", "manifold_4b4b", "manifold_5b5b_fp16"} <= set(registry)
    assert registry[HEADLINE].num_bits_key != registry[HEADLINE].num_bits_value


def test_supported_dtypes_covers_presets():
    assert plugin.supported_dtypes() == ALL_DTYPES
    assert manifold_kv.list_dtypes() == {
        name: float(cfg.bytes_per_head_per_token) for name, cfg in PRESETS.items()
    }


# ---------------------------------------------------------------------------
# 3. dtype -> preset mapping
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_dtype_maps_to_its_preset(dtype):
    assert plugin.normalize_dtype(dtype) == dtype
    assert plugin.preset_name_for_dtype(dtype) == dtype
    assert plugin.config_for_dtype(dtype) is PRESETS[dtype]
    assert plugin.is_manifold_dtype(dtype) is True
    assert plugin.handler_for_dtype(dtype).cfg is PRESETS[dtype]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("manifold_4b2b", "manifold_4b2b"),
        ("  MANIFOLD_4B2B ", "manifold_4b2b"),
        ("manifold-4b2b", "manifold_4b2b"),
        ("mkv_4b2b", "manifold_4b2b"),
        ("MKV-2b2b", "manifold_2b2b"),
        ("manifoldkv_5b5b_fp16", "manifold_5b5b_fp16"),
    ],
)
def test_dtype_aliases_normalise(raw, expected):
    assert plugin.normalize_dtype(raw) == expected
    assert plugin.preset_name_for_dtype(raw) == expected


@pytest.mark.parametrize("bad", ["fp8", "auto", "bfloat16", "manifold_9b9b", "", "manifold_"])
def test_unknown_dtype_is_rejected(bad):
    assert plugin.is_manifold_dtype(bad) is False
    with pytest.raises(ValueError) as excinfo:
        plugin.config_for_dtype(bad)
    assert "expected one of" in str(excinfo.value)
    assert "manifold_4b2b" in str(excinfo.value)


def test_non_string_dtype_is_rejected():
    for bad in (None, 4, 4.0):
        assert plugin.is_manifold_dtype(bad) is False
        with pytest.raises(TypeError):
            plugin.normalize_dtype(bad)


def test_preset_from_env(monkeypatch):
    monkeypatch.delenv(plugin.DTYPE_ENV_VAR, raising=False)
    assert plugin.preset_from_env() is None
    monkeypatch.setenv(plugin.DTYPE_ENV_VAR, "mkv_4b2b")
    assert plugin.preset_from_env() == "manifold_4b2b"


# ---------------------------------------------------------------------------
# 4. registration against a (fake) vLLM
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("style", ["two_arg", "decorator", "handler_only"])
def test_register_against_pluggable_hook(monkeypatch, style):
    state = install_fake_vllm(monkeypatch, hook_style=style)
    result = plugin.register(force=True)

    assert result.vllm_available is True
    assert result.hook == "vllm.config.cache"
    assert result.registered == ALL_DTYPES
    assert result.ok and bool(result)
    assert set(state["captured"]) == set(ALL_DTYPES)
    assert len(state["calls"]) == len(ALL_DTYPES)
    for name, handler in state["captured"].items():
        assert handler.dtype == name
        assert handler.bytes_per_head_per_token() == pytest.approx(
            float(PRESETS[name].bytes_per_head_per_token)
        )
        # KVQuantMode.CUSTOM was advertised by the fake vLLM and must be tagged
        assert getattr(handler, "kv_quant_mode", None) == "CUSTOM"


def test_register_falls_back_to_str_dtype_map(monkeypatch):
    state = install_fake_vllm(monkeypatch, with_hook=False)
    result = plugin.register(force=True)

    assert result.vllm_available is True
    assert result.hook == "str_dtype_map_fallback"
    assert result.registered == ALL_DTYPES
    assert "no pluggable kv_cache_dtype hook" in result.reason
    for name in ALL_DTYPES:
        assert state["str_map"][name] is torch.uint8
    # pre-existing entries are untouched
    assert state["str_map"]["auto"] is torch.bfloat16


def test_register_survives_a_broken_hook(monkeypatch):
    state = install_fake_vllm(monkeypatch)
    cache = sys.modules["vllm.config.cache"]
    calls = {"n": 0}

    def boom(name, handler, *args, **kwargs):
        calls["n"] += 1
        if name == HEADLINE:
            raise RuntimeError("upstream hook rejected this dtype")
        state["captured"][name] = handler

    cache.register_kv_cache_dtype = boom
    result = plugin.register(force=True)

    assert calls["n"] == len(ALL_DTYPES)
    assert HEADLINE not in result.registered
    assert len(result.registered) == len(ALL_DTYPES) - 1
    assert any("upstream hook rejected" in e for e in result.errors)


# ---------------------------------------------------------------------------
# 5. advertised byte accounting per dtype
# ---------------------------------------------------------------------------
def test_headline_4b2b_byte_accounting():
    bytes_per_head = plugin.bytes_per_head_per_token(HEADLINE)
    assert bytes_per_head == pytest.approx(108.0, abs=1e-9)
    # 3.375 bits per K/V coordinate at D=128; 512 B BF16 / 108 B = 4.7407x
    assert plugin.handler_for_dtype(HEADLINE).bits_per_coordinate == pytest.approx(3.375, abs=1e-9)
    assert plugin.compression_ratio(HEADLINE) == pytest.approx(4.7407, abs=1e-3)
    assert 2 * 128 * 2 / bytes_per_head == pytest.approx(4.7407, abs=1e-3)
    assert plugin.bytes_per_token(HEADLINE, 8) == pytest.approx(864.0, abs=1e-9)
    assert plugin.bytes_per_token(HEADLINE, 1) == pytest.approx(108.0, abs=1e-9)


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_advertised_bytes_match_the_layout(dtype):
    cfg = PRESETS[dtype]
    handler = plugin.handler_for_dtype(dtype)
    advertised = float(cfg.bytes_per_head_per_token)

    assert plugin.bytes_per_head_per_token(dtype) == pytest.approx(advertised)
    assert handler.bytes_per_head_per_token() == pytest.approx(advertised)
    for heads in (1, 2, 4, 8, 16):
        assert handler.bytes_per_token(heads) == pytest.approx(heads * advertised)
    assert handler.compression_ratio > 1.0
    assert isinstance(handler.describe()["head_dim"], int)
    # Self-consistency: the ratio is vs BF16 K+V at the same head_dim (2% slack for
    # pool-vs-wire accounting differences).
    bf16_bytes = 2.0 * float(handler.describe()["head_dim"]) * 2.0
    assert handler.compression_ratio == pytest.approx(bf16_bytes / advertised, rel=0.02)
    # bpw sits between the raw payload and payload + ~2 bits of per-token overhead.
    payload_bpw = (handler.num_bits_key + handler.num_bits_value) / 2.0
    assert payload_bpw <= handler.bits_per_coordinate <= payload_bpw + 2.0


def test_describe_dtypes_table():
    rows = plugin.describe_dtypes(num_kv_heads=8)
    assert [r["dtype"] for r in rows] == list(ALL_DTYPES)
    for row in rows:
        for key in (
            "dtype",
            "k_bits",
            "v_bits",
            "asymmetric",
            "head_dim",
            "sub_block",
            "bytes_per_head_per_token",
            "bits_per_coordinate",
            "compression_ratio",
            "num_kv_heads",
            "bytes_per_token",
        ):
            assert key in row
        assert row["k_bits"] in (1, 2, 3, 4, 5)
        assert row["v_bits"] in (1, 2, 3, 4, 5)
        assert row["asymmetric"] == (row["k_bits"] != row["v_bits"])
        assert row["sub_block"] >= 1
        assert row["bytes_per_token"] == pytest.approx(8 * row["bytes_per_head_per_token"])
    headline = [r for r in rows if r["dtype"] == HEADLINE][0]
    assert headline["asymmetric"] is True
    assert (headline["k_bits"], headline["v_bits"]) == (4, 2)


def test_page_geometry():
    geom = plugin.page_geometry(num_kv_heads=8, dtype=HEADLINE)
    cfg = PRESETS[HEADLINE]
    assert geom["sub_block_size"] == 64
    assert geom["sub_blocks_per_page"] == 4
    assert geom["block_size"] == 256
    assert geom["packed_bytes"] == pytest.approx(8 * 108.0 * 256)
    assert geom["sink_bytes"] == pytest.approx(4 * 2 * 8 * 128 * 2)
    assert geom["page_bytes"] == pytest.approx(geom["packed_bytes"] + geom["sink_bytes"])
    assert geom["page_bytes_padded"] % 4096 == 0
    assert geom["page_bytes_padded"] >= geom["page_bytes"]
    assert geom["effective_bytes_per_token"] >= plugin.bytes_per_token(HEADLINE, 8)
    # the geometry we hand vLLM is the geometry the layout declares, not a guess
    if hasattr(cfg, "sub_block"):
        assert geom["sub_block_size"] == cfg.sub_block
    if hasattr(cfg, "num_exact_sinks"):
        assert geom["num_exact_sinks"] == cfg.num_exact_sinks


def test_bits_per_coordinate_mirrors_the_layout():
    for dtype in ALL_DTYPES:
        cfg = PRESETS[dtype]
        handler = plugin.handler_for_dtype(dtype)
        if hasattr(cfg, "bits_per_weight"):
            assert handler.bits_per_coordinate == pytest.approx(float(cfg.bits_per_weight))
        assert handler.bits_per_coordinate == pytest.approx(
            8.0 * float(cfg.bytes_per_head_per_token) / (2.0 * float(cfg.head_dim))
        )


def test_kv_cache_specs_need_vllm():
    if vllm_backend.HAVE_VLLM:  # pragma: no cover - only where vLLM is installed
        pytest.skip("vLLM present; the spec builder is exercised by the backend tests")
    with pytest.raises(RuntimeError, match=r"pip install 'gigakv\[vllm\]'"):
        vllm_backend.make_kv_cache_specs(8, HEADLINE)


# ---------------------------------------------------------------------------
# 6. serve launcher
# ---------------------------------------------------------------------------
def test_serve_lists_dtypes(capsys):
    assert serve.main(["--list-kv-cache-dtypes"]) == 0
    out = capsys.readouterr().out
    for dtype in ALL_DTYPES:
        assert dtype in out
    assert "108.0" in out


def test_serve_help_needs_no_vllm(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        serve.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "--kv-cache-dtype" in out
    assert HEADLINE in out  # the preset list lives in the epilog


def test_serve_dry_run_forwards_to_vllm(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    rc = serve.main(
        [
            "--dry-run",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--kv-cache-dtype",
            "mkv_4b2b",
            "--port",
            "8001",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("MANIFOLD_KV=manifold_4b2b vllm serve Qwen/Qwen3-4B-Instruct-2507")
    assert "--kv-cache-dtype manifold_4b2b" in out
    assert out.endswith("--port 8001")


def test_serve_defaults_to_headline_dtype(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    monkeypatch.delenv(plugin.DTYPE_ENV_VAR, raising=False)
    assert serve.main(["--dry-run", "some/model"]) == 0
    out = capsys.readouterr().out
    assert ("MANIFOLD_KV=%s" % serve.DEFAULT_DTYPE) in out
    assert serve.DEFAULT_DTYPE == DEFAULT_HEADLINE


def test_serve_rejects_unknown_dtype(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    rc = serve.main(["some/model", "--kv-cache-dtype", "fp8"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "unknown ManifoldKV kv_cache_dtype" in err
    assert HEADLINE in err


def test_serve_without_vllm_prints_hint_not_traceback(monkeypatch, capsys):
    hide_vllm(monkeypatch)
    rc = serve.main(["some/model", "--kv-cache-dtype", HEADLINE])
    assert rc == 2
    err = capsys.readouterr().err
    assert "vLLM is not installed" in err
    assert "pip install 'gigakv[vllm]'" in err


def test_serve_launch_uses_vllm_cli(monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    seen = {}

    def fake_cli_main(argv):
        seen["argv"] = list(argv)
        seen["dtype_env"] = os.environ.get(plugin.DTYPE_ENV_VAR)
        return 0

    pkg = types.ModuleType("vllm.entrypoints.cli.main")
    pkg.main = fake_cli_main
    for name in ("vllm", "vllm.entrypoints", "vllm.entrypoints.cli"):
        fake = types.ModuleType(name)
        fake.__path__ = []
        monkeypatch.setitem(sys.modules, name, fake)
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", pkg)
    monkeypatch.setattr(plugin, "HAVE_VLLM", True)
    monkeypatch.setattr(serve, "have_vllm", lambda: True)

    assert serve.main(["some/model", "--kv-cache-dtype", "manifold_4b4b", "--port", "8002"]) == 0
    assert seen["argv"] == [
        "serve",
        "some/model",
        "--kv-cache-dtype",
        "manifold_4b4b",
        "--port",
        "8002",
    ]
    assert seen["dtype_env"] == "manifold_4b4b"


def test_module_entry_points_run():
    for args in (["--help"], ["--list-kv-cache-dtypes"], ["--version"]):
        proc = subprocess.run(
            [sys.executable, "-m", "manifold_kv.serve", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
        )
        assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(
        [sys.executable, "-m", "manifold_kv.plugin", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert [row["dtype"] for row in payload["dtypes"]] == list(ALL_DTYPES)
    assert payload["registered"] == []


# ---------------------------------------------------------------------------
# 7. shipped distribution metadata
# ---------------------------------------------------------------------------
def test_pyproject_metadata():
    tomllib = pytest.importorskip("tomllib")
    with open(REPO_ROOT / "pyproject.toml", "rb") as handle:
        meta = tomllib.load(handle)

    project = meta["project"]
    assert project["name"] == "gigakv"
    assert project["version"] == "0.5.5"
    license_field = project["license"]
    assert (license_field == "Apache-2.0") or (license_field.get("text") == "Apache-2.0")
    assert ">=3.10" in project["requires-python"]
    assert any(dep.replace(" ", "").startswith("torch>=2.3") for dep in project["dependencies"])
    extras = project["optional-dependencies"]
    assert any(dep.startswith("triton") for dep in extras["triton"])
    assert any(dep.startswith("vllm") for dep in extras["vllm"])
    assert project["scripts"]["gigakv-serve"] == "gigakv.serve:main"
    assert project["scripts"]["manifold-kv-serve"] == "gigakv.serve:main"
    entry_points = project["entry-points"]["vllm.general_plugins"]
    assert entry_points["gigakv"] == "gigakv.plugin:register"
    assert meta["build-system"]["build-backend"] == "setuptools.build_meta"


def test_package_is_the_root_package():
    # Guards against the stale vllm_pr/ v1 prototype being imported by mistake.
    assert Path(manifold_kv.__file__).parent == REPO_ROOT / "manifold_kv"
    assert manifold_kv.__version__ == "0.5.5"
    assert manifold_kv.DEFAULT_PRESET == DEFAULT_HEADLINE
    assert manifold_kv.preset(HEADLINE) is PRESETS[HEADLINE]
    assert manifold_kv.preset(DEFAULT_HEADLINE) is PRESETS[DEFAULT_HEADLINE]
    with pytest.raises(ValueError):
        manifold_kv.preset("manifold_9b9b")
    assert callable(manifold_kv.register)


def test_real_vllm_class_decorator_and_runtime_hooks(monkeypatch):
    """Simulate real upstream vLLM's `@register_kv_cache_dtype(name)` class-decorator
    (`inst = cls(); inst.torch_dtype(); inst.quant_mode()`), `AttentionBackendEnum.register`,
    platform routing, and post-load QK-norm attachment (including zero-centered 1+w norms)."""
    import types

    from manifold_kv.vllm_ops import compute_postrope_cs_precond

    registered_handlers = {}
    str_map = {"auto": torch.bfloat16}

    class _FakeKVQuantMode:
        CUSTOM = 15

    def real_style_register_kv_cache_dtype(name: str):
        def _decorate(cls):
            inst = cls()
            str_map[name] = inst.torch_dtype()
            registered_handlers[name] = inst
            return cls

        return _decorate

    class _FakeEnumMember:
        def __init__(self, name: str, path: str) -> None:
            self._name_ = name
            self._value_ = path

        def get_path(self) -> str:
            return self._value_

    class _FakeAttentionBackendEnum:
        _members = {}

        @classmethod
        def register(cls, name: str, path: str):
            m = _FakeEnumMember(name, path)
            cls._members[name] = m
            setattr(cls, name, m)
            return m

    class _FakeCudaPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads=None):
            return selected_backend.get_path() if selected_backend is not None else "FLASH_ATTN"

    class _FakeXPUPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads=None):
            return "FLASH_ATTN_XPU"

    class _ZeroCenteredNorm(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(dim))
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            return (x.float() * rms * (1.0 + self.weight.float())).to(x.dtype)

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = torch.nn.Module()
            self.block.attn = torch.nn.Module()
            self.block.attn.head_size = 64
            self.block.k_norm = _ZeroCenteredNorm(64)
            self.block.q_norm = _ZeroCenteredNorm(64)
            with torch.no_grad():
                self.block.k_norm.weight.zero_()
                self.block.q_norm.weight.fill_(1.0)
            self.block.rotary_emb = types.SimpleNamespace(rotary_dim=64, is_neox_style=True)

    class _FakeBaseModelLoader:
        def load_model(self, vllm_config, model_config):
            return _FakeModel()

    # Build fake vllm module hierarchy
    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    cfg_pkg = types.ModuleType("vllm.config")
    cfg_pkg.__path__ = []
    cache_mod = types.ModuleType("vllm.config.cache")
    cache_mod.register_kv_cache_dtype = real_style_register_kv_cache_dtype
    cache_mod.KVQuantMode = _FakeKVQuantMode
    cache_mod.STR_DTYPE_TO_TORCH_DTYPE = str_map

    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    attn_pkg = types.ModuleType("vllm.v1.attention")
    attn_pkg.__path__ = []
    backends_pkg = types.ModuleType("vllm.v1.attention.backends")
    backends_pkg.__path__ = []
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = _FakeAttentionBackendEnum

    plat_pkg = types.ModuleType("vllm.platforms")
    plat_pkg.__path__ = []
    cuda_mod = types.ModuleType("vllm.platforms.cuda")
    cuda_mod.CudaPlatformBase = _FakeCudaPlatformBase
    xpu_mod = types.ModuleType("vllm.platforms.xpu")
    xpu_mod.XPUPlatformBase = _FakeXPUPlatformBase

    me_pkg = types.ModuleType("vllm.model_executor")
    me_pkg.__path__ = []
    ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
    ml_pkg.__path__ = []
    bl_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    bl_mod.BaseModelLoader = _FakeBaseModelLoader

    for name, mod in {
        "vllm": vllm_pkg,
        "vllm.config": cfg_pkg,
        "vllm.config.cache": cache_mod,
        "vllm.v1": v1_pkg,
        "vllm.v1.attention": attn_pkg,
        "vllm.v1.attention.backends": backends_pkg,
        "vllm.v1.attention.backends.registry": reg_mod,
        "vllm.platforms": plat_pkg,
        "vllm.platforms.cuda": cuda_mod,
        "vllm.platforms.xpu": xpu_mod,
        "vllm.model_executor": me_pkg,
        "vllm.model_executor.model_loader": ml_pkg,
        "vllm.model_executor.model_loader.base_loader": bl_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)

    res = plugin.register(force=True)
    assert res.ok
    assert "manifold_4b4b" in registered_handlers
    assert "manifold_s4d_2b2b" in registered_handlers
    assert registered_handlers["manifold_4b4b"].quant_mode() == _FakeKVQuantMode.CUSTOM
    assert str_map["manifold_4b4b"] is torch.uint8

    # Backend enums registered
    assert hasattr(_FakeAttentionBackendEnum, "MANIFOLD_4B4B")
    assert hasattr(_FakeAttentionBackendEnum, "MANIFOLD_S4D_2B2B")

    # Platform routing routes manifold_4b4b to Manifold4B4BBackend, leaves auto untouched
    sel_4b = types.SimpleNamespace(kv_cache_dtype="manifold_4b4b")
    sel_auto = types.SimpleNamespace(kv_cache_dtype="auto")
    assert _FakeCudaPlatformBase.get_attn_backend_cls(None, sel_4b).endswith("Manifold4B4BBackend")
    assert _FakeCudaPlatformBase.get_attn_backend_cls(None, sel_auto) == "FLASH_ATTN"
    assert _FakeXPUPlatformBase.get_attn_backend_cls(None, sel_4b).endswith("Manifold4B4BBackend")
    assert _FakeXPUPlatformBase.get_attn_backend_cls(None, sel_auto) == "FLASH_ATTN_XPU"

    # Model loader hook attaches effective 1 + w weights on zero-centered norm
    loader = _FakeBaseModelLoader()
    vllm_cfg = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b"))
    m = loader.load_model(vllm_cfg, None)
    kw, qw, rot_dim = m.block.attn._mkv_qk_norm
    assert rot_dim == 64
    assert torch.allclose(kw, torch.ones(64), atol=1e-5)
    assert torch.allclose(qw, torch.full((64,), 2.0), atol=1e-5)
    dq, dk_inv = compute_postrope_cs_precond(kw, qw, rot_dim)
    assert (dk_inv > 0.5).all()
    assert torch.allclose(dq * dk_inv, torch.ones(64), atol=1e-5)


def test_plugin_skips_override_when_in_tree_manifold_present(monkeypatch):
    """B10: Must not overwrite native PR #72859 KVQuantMode.is_manifold with CUSTOM."""
    hook_calls = []
    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    cfg_pkg = types.ModuleType("vllm.config")
    cfg_pkg.__path__ = []
    cache_mod = types.ModuleType("vllm.config.cache")
    cache_mod.register_kv_cache_dtype = lambda *a, **kw: hook_calls.append((a, kw))
    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    attn_pkg = types.ModuleType("vllm.v1.attention")
    attn_pkg.__path__ = []
    backends_pkg = types.ModuleType("vllm.v1.attention.backends")
    backends_pkg.__path__ = []
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = types.SimpleNamespace(MANIFOLD_KV="in_tree")
    for name, mod in {
        "vllm": vllm_pkg,
        "vllm.config": cfg_pkg,
        "vllm.config.cache": cache_mod,
        "vllm.v1": v1_pkg,
        "vllm.v1.attention": attn_pkg,
        "vllm.v1.attention.backends": backends_pkg,
        "vllm.v1.attention.backends.registry": reg_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)
    res = plugin.register(force=True)
    assert res.ok
    assert res.hook == "in_tree"
    assert hook_calls == []


def test_plugin_does_not_import_xpu_on_cuda_and_filters_presets(monkeypatch):
    """B11/B12: Never import vllm.platforms.xpu on CUDA, forward *args/**kwargs,
    filter registered dtypes to backed presets, and patch non-super model loaders."""
    import builtins

    imported_xpu = []
    orig_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "vllm.platforms.xpu":
            imported_xpu.append(name)
            raise AssertionError("vllm.platforms.xpu must not be imported on CUDA")
        return orig_import(name, *args, **kwargs)

    registered_names = []

    def fake_reg(name: str):
        def _dec(cls):
            registered_names.append(name)
            return cls
        return _dec

    class _FakeEnum:
        @classmethod
        def register(cls, name: str, path: str):
            m = types.SimpleNamespace(get_path=lambda p=path: p)
            setattr(cls, name, m)
            return m

    seen_cuda_kwargs = {}

    class _FakeCudaPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            seen_cuda_kwargs["args"] = args
            seen_cuda_kwargs["kwargs"] = kwargs
            return selected_backend.get_path() if selected_backend is not None else "FLASH"

    class _FakeIpcLoader:
        def load_model(self, vllm_config, model_config):
            m = torch.nn.Module()
            m.block = torch.nn.Module()
            m.block.attn = torch.nn.Module()
            m.block.attn.head_size = 64
            m.block.k_norm = torch.nn.RMSNorm(64)
            m.block.q_norm = torch.nn.RMSNorm(64)
            m.rotary_emb = types.SimpleNamespace(rotary_dim=64, is_neox_style=False)
            return m

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    cfg_pkg = types.ModuleType("vllm.config")
    cfg_pkg.__path__ = []
    cache_mod = types.ModuleType("vllm.config.cache")
    cache_mod.register_kv_cache_dtype = fake_reg
    cache_mod.KVQuantMode = types.SimpleNamespace(CUSTOM=15)
    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    attn_pkg = types.ModuleType("vllm.v1.attention")
    attn_pkg.__path__ = []
    backends_pkg = types.ModuleType("vllm.v1.attention.backends")
    backends_pkg.__path__ = []
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = _FakeEnum
    plat_pkg = types.ModuleType("vllm.platforms")
    plat_pkg.__path__ = []
    cuda_mod = types.ModuleType("vllm.platforms.cuda")
    cuda_mod.CudaPlatformBase = _FakeCudaPlatformBase
    me_pkg = types.ModuleType("vllm.model_executor")
    me_pkg.__path__ = []
    ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
    ml_pkg.__path__ = []
    ipc_mod = types.ModuleType("vllm.model_executor.model_loader.ipc_weight_cache_loader")
    ipc_mod.IpcWeightCacheLoader = _FakeIpcLoader

    monkeypatch.delitem(sys.modules, "vllm.platforms.xpu", raising=False)
    for name, mod in {
        "vllm": vllm_pkg,
        "vllm.config": cfg_pkg,
        "vllm.config.cache": cache_mod,
        "vllm.v1": v1_pkg,
        "vllm.v1.attention": attn_pkg,
        "vllm.v1.attention.backends": backends_pkg,
        "vllm.v1.attention.backends.registry": reg_mod,
        "vllm.platforms": plat_pkg,
        "vllm.platforms.cuda": cuda_mod,
        "vllm.model_executor": me_pkg,
        "vllm.model_executor.model_loader": ml_pkg,
        "vllm.model_executor.model_loader.ipc_weight_cache_loader": ipc_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)
    monkeypatch.setattr(builtins, "__import__", guarded_import)

    res = plugin.register(force=True)
    assert res.ok
    assert imported_xpu == []
    assert set(registered_names) == set(plugin._BACKEND_ENUM_MAP)

    # Extra args/kwargs forwarded cleanly to CudaPlatformBase.get_attn_backend_cls
    sel = types.SimpleNamespace(kv_cache_dtype="manifold_2b2b")
    out = _FakeCudaPlatformBase.get_attn_backend_cls(None, sel, 32, extra_flag=True)
    assert out.endswith("Manifold2B2BBackend")
    assert seen_cuda_kwargs == {"args": (32,), "kwargs": {"extra_flag": True}}

    # IpcWeightCacheLoader hook attaches QK-norm + falls back to model.rotary_emb
    loader = _FakeIpcLoader()
    vllm_cfg = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="manifold_2b2b"))
    m = loader.load_model(vllm_cfg, None)
    assert hasattr(m.block.attn, "_mkv_qk_norm")
    assert m.block.attn._mkv_qk_norm_neox is False


def test_gemma4_triton_attn_override_and_explicit_backend_preserved(monkeypatch):
    """Regression for Gemma-4 TRITON_ATTN forced-backend override:
    - When Gemma-4 forces `TRITON_ATTN` on non-FA4 GPUs, `manifold_*` KV dtypes MUST
      cleanly route to `Manifold*Backend` (both via `Gemma4Config.verify_and_update_config`
      AND via `CudaPlatformBase` / `XPUPlatformBase.get_attn_backend_cls`).
    - Non-manifold dtypes (`auto` / `fp8`) with `TRITON_ATTN` remain untouched.
    - Explicit non-conflicting user `--attention-backend` overrides (e.g. `MANIFOLD_4B4B`,
      or explicit `FLASH_ATTN` / `TRITON_ATTN` for `auto`) are preserved!
    """
    class _FakeEnumMember:
        def __init__(self, name: str, path: str) -> None:
            self.name = name
            self._value_ = path

        def get_path(self) -> str:
            return self._value_

    class _FakeEnum:
        TRITON_ATTN = _FakeEnumMember("TRITON_ATTN", "vllm.TritonAttentionBackend")
        FLASH_ATTN = _FakeEnumMember("FLASH_ATTN", "vllm.FlashAttentionBackend")

        @classmethod
        def register(cls, name: str, path: str):
            m = _FakeEnumMember(name, path)
            setattr(cls, name, m)
            return m

    class _FakeCudaPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            return selected_backend.get_path() if selected_backend is not None else "FLASH_ATTN"

    class _FakeXPUPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            return selected_backend.get_path() if selected_backend is not None else "FLASH_ATTN_XPU"

    class _FakeGemma4Config:
        @staticmethod
        def verify_and_update_config(vllm_config):
            if vllm_config.attention_config.backend is None:
                vllm_config.attention_config.backend = _FakeEnum.TRITON_ATTN

    class _FakeEmbeddingGemma2ModelConfig(_FakeGemma4Config):
        @staticmethod
        def verify_and_update_config(vllm_config):
            _FakeGemma4Config.verify_and_update_config(vllm_config)
            if vllm_config.attention_config.backend is None:
                vllm_config.attention_config.backend = _FakeEnum.TRITON_ATTN
            if vllm_config.model_config.max_model_len > 8192:
                vllm_config.model_config.max_model_len = 8192

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    cfg_pkg = types.ModuleType("vllm.config")
    cfg_pkg.__path__ = []
    cache_mod = types.ModuleType("vllm.config.cache")
    cache_mod.register_kv_cache_dtype = lambda name, handler: None
    cache_mod.KVQuantMode = types.SimpleNamespace(CUSTOM=15)
    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    attn_pkg = types.ModuleType("vllm.v1.attention")
    attn_pkg.__path__ = []
    backends_pkg = types.ModuleType("vllm.v1.attention.backends")
    backends_pkg.__path__ = []
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = _FakeEnum
    plat_pkg = types.ModuleType("vllm.platforms")
    plat_pkg.__path__ = []
    cuda_mod = types.ModuleType("vllm.platforms.cuda")
    cuda_mod.CudaPlatformBase = _FakeCudaPlatformBase
    xpu_mod = types.ModuleType("vllm.platforms.xpu")
    xpu_mod.XPUPlatformBase = _FakeXPUPlatformBase
    me_pkg = types.ModuleType("vllm.model_executor")
    me_pkg.__path__ = []
    models_pkg = types.ModuleType("vllm.model_executor.models")
    models_pkg.__path__ = []
    mcfg_mod = types.ModuleType("vllm.model_executor.models.config")
    mcfg_mod.Gemma4Config = _FakeGemma4Config
    mcfg_mod.EmbeddingGemma2ModelConfig = _FakeEmbeddingGemma2ModelConfig

    for name, mod in {
        "vllm": vllm_pkg,
        "vllm.config": cfg_pkg,
        "vllm.config.cache": cache_mod,
        "vllm.v1": v1_pkg,
        "vllm.v1.attention": attn_pkg,
        "vllm.v1.attention.backends": backends_pkg,
        "vllm.v1.attention.backends.registry": reg_mod,
        "vllm.platforms": plat_pkg,
        "vllm.platforms.cuda": cuda_mod,
        "vllm.platforms.xpu": xpu_mod,
        "vllm.model_executor": me_pkg,
        "vllm.model_executor.models": models_pkg,
        "vllm.model_executor.models.config": mcfg_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)

    res = plugin.register(force=True)
    assert res.ok

    # 1. Selector / Platform routing: forced TRITON_ATTN + manifold_4b4b -> Manifold4B4BBackend!
    sel_4b = types.SimpleNamespace(kv_cache_dtype="manifold_4b4b", use_mla=False)
    sel_auto = types.SimpleNamespace(kv_cache_dtype="auto", use_mla=False)
    sel_mla = types.SimpleNamespace(kv_cache_dtype="manifold_4b4b", use_mla=True)
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        _FakeEnum.TRITON_ATTN, sel_4b
    ).endswith("Manifold4B4BBackend")
    assert _FakeXPUPlatformBase.get_attn_backend_cls(
        _FakeEnum.TRITON_ATTN, sel_4b
    ).endswith("Manifold4B4BBackend")

    # 2. Non-manifold dtypes and MLA layers preserve TRITON_ATTN untouched!
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        _FakeEnum.TRITON_ATTN, sel_auto
    ) == "vllm.TritonAttentionBackend"
    assert _FakeXPUPlatformBase.get_attn_backend_cls(
        _FakeEnum.TRITON_ATTN, sel_auto
    ) == "vllm.TritonAttentionBackend"
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        _FakeEnum.TRITON_ATTN, sel_mla
    ) == "vllm.TritonAttentionBackend"

    # 3. Explicit non-conflicting user `--attention-backend` override preserved!
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        _FakeEnum.MANIFOLD_4B4B, sel_4b
    ).endswith("Manifold4B4BBackend")
    assert _FakeXPUPlatformBase.get_attn_backend_cls(
        _FakeEnum.MANIFOLD_4B4B, sel_4b
    ).endswith("Manifold4B4BBackend")
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        _FakeEnum.FLASH_ATTN, sel_4b
    ) == "vllm.FlashAttentionBackend"

    # 3b. Non-causal (DFlash/DSpark): routes natively when GIGAKV_NON_CAUSAL_NATIVE=1
    #     (default), falls back to auto when GIGAKV_NON_CAUSAL_NATIVE=0; encoder layers
    #     ALWAYS fall back to auto and never route to Manifold!
    sel_non_causal = types.SimpleNamespace(
        kv_cache_dtype="manifold_4b4b", use_mla=False, use_non_causal=True
    )
    sel_enc = types.SimpleNamespace(
        kv_cache_dtype="manifold_4b4b", use_mla=False, attn_type="ENCODER_ONLY"
    )
    monkeypatch.delenv("GIGAKV_NON_CAUSAL_NATIVE", raising=False)
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        None, sel_non_causal
    ).endswith("Manifold4B4BBackend")
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        _FakeEnum.TRITON_ATTN, sel_non_causal
    ).endswith("Manifold4B4BBackend")
    monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "0")
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        None, sel_non_causal
    ) == "FLASH_ATTN"
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        _FakeEnum.TRITON_ATTN, sel_non_causal
    ) == "vllm.TritonAttentionBackend"
    assert _FakeCudaPlatformBase.get_attn_backend_cls(
        None, sel_enc
    ) == "FLASH_ATTN"

    # 4. Gemma4Config & EmbeddingGemma2ModelConfig are NOT mutated to dynamically-
    #    registered MANIFOLD_* enums (keeps VllmConfig picklable across spawn, and
    #    preserves skip-layers / separate drafters). Per-layer platform routing above
    #    handles TRITON_ATTN -> MANIFOLD_* for manifold_* layers only.
    g4_cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b"),
        attention_config=types.SimpleNamespace(backend=None),
        model_config=types.SimpleNamespace(use_mla=False, max_model_len=32768),
    )
    _FakeGemma4Config.verify_and_update_config(g4_cfg)
    assert g4_cfg.attention_config.backend is _FakeEnum.TRITON_ATTN

    eg2_cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b"),
        attention_config=types.SimpleNamespace(backend=None),
        model_config=types.SimpleNamespace(use_mla=False, max_model_len=32768),
    )
    _FakeEmbeddingGemma2ModelConfig.verify_and_update_config(eg2_cfg)
    assert eg2_cfg.attention_config.backend is _FakeEnum.TRITON_ATTN
    assert eg2_cfg.model_config.max_model_len == 8192

    # Non-manifold Gemma-4 config still selects TRITON_ATTN as stock vLLM expects
    g4_auto = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="auto"),
        attention_config=types.SimpleNamespace(backend=None),
        model_config=types.SimpleNamespace(use_mla=False, max_model_len=32768),
    )
    _FakeGemma4Config.verify_and_update_config(g4_auto)
    assert g4_auto.attention_config.backend is _FakeEnum.TRITON_ATTN


def _spawn_unpickle_enum_worker(payload: bytes) -> dict:
    """Fresh spawned child target: unpickles AttentionBackendEnum.MANIFOLD_4B4B
    BEFORE load_general_plugins() runs, verifies zero CUDA init, and re-pickles
    for a nested 2nd-hop spawn boundary."""
    import pickle
    import torch

    member = pickle.loads(payload)
    cuda_init_after = bool(torch.cuda.is_initialized())
    # Nested re-pickle before load_general_plugins() must still use custom reducer
    repickled = pickle.dumps(member, protocol=pickle.HIGHEST_PROTOCOL)
    member2 = pickle.loads(repickled)
    # Subsequent plugin registration must be idempotent
    import manifold_kv.plugin as _plugin

    res = _plugin.register(force=True)
    return {
        "name": member.name,
        "value": member.value,
        "same_after_repickle": member2 is member,
        "cuda_init_after": cuda_init_after,
        "reg_ok": res.ok,
    }


def test_unpickle_manifold_backend_enum_allowlist_and_spawn():
    """Issue #1 / #1b: allowlist rejects non-Manifold paths, and real spawn
    child unpickles MANIFOLD_4B4B across protocols 0..5 before plugin load."""
    with pytest.raises(ValueError, match="refusing to unpickle"):
        plugin._unpickle_manifold_backend_enum("FLASH_ATTN", "os.system")
    with pytest.raises(ValueError, match="refusing to unpickle"):
        plugin._unpickle_manifold_backend_enum("MANIFOLD_4B4B", "evil.Backend")

    try:
        import vllm.v1.attention.backends.registry as reg_mod
    except Exception:
        pytest.skip("vllm not installed in this venv")

    import multiprocessing
    import pickle

    plugin.register(force=True)
    enum_cls = reg_mod.AttentionBackendEnum
    if hasattr(enum_cls, "MANIFOLD_KV"):
        pytest.skip("in-tree PR #72859 MANIFOLD_KV present")
    member = enum_cls.MANIFOLD_4B4B

    # Verify all pickle protocols 0..HIGHEST use our top-level unpickler
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        data = pickle.dumps(member, protocol=proto)
        assert b"_unpickle_manifold_backend_enum" in data
        assert pickle.loads(data) is member
        # Built-in enum still pickles normally
        fa_data = pickle.dumps(enum_cls.FLASH_ATTN, protocol=proto)
        assert b"_unpickle_manifold_backend_enum" not in fa_data
        assert pickle.loads(fa_data) is enum_cls.FLASH_ATTN

    # Real multiprocessing.get_context("spawn") child before load_general_plugins()
    ctx = multiprocessing.get_context("spawn")
    payload = pickle.dumps(member, protocol=pickle.HIGHEST_PROTOCOL)
    with ctx.Pool(1) as pool:
        info = pool.apply(_spawn_unpickle_enum_worker, (payload,))
    assert info["name"] == "MANIFOLD_4B4B"
    assert info["value"].endswith("Manifold4B4BBackend")
    assert info["same_after_repickle"] is True
    assert info["cuda_init_after"] is False
    assert info["reg_ok"] is True


def test_hybrid_dflash_alignment_no_coprime_blowup():
    """Issue #2B / #4: B_max hybrid alignment prevents 70-140x coprime LCM
    blowup on GDN hybrids + separate DFlash drafter, keeps draft contiguous,
    preserves block_stride % ratio == 0, and preserves LFM3-1.7B same-dtype."""
    import math
    import torch
    from manifold_kv.vllm_ops import slot_size

    try:
        from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
        from manifold_kv.vllm_attn_backend import MANIFOLD_BACKEND_CLASSES
    except Exception:
        pytest.skip("vllm not installed in this venv")

    mkv_cls = MANIFOLD_BACKEND_CLASSES["manifold_4b4b"]

    def _make_cfg(hkt, dt, hkd, dd, spec_dtype, non_causal=False):
        target_mc = types.SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=False,
            get_num_kv_heads=lambda pc: hkt,
            get_head_size=lambda: dt,
        )
        draft_hf = types.SimpleNamespace(
            layer_types=["full_attention"] * 5,
            is_causal=not non_causal,
        )
        draft_mc = types.SimpleNamespace(
            dtype=torch.bfloat16,
            use_mla=False,
            hf_config=draft_hf,
            get_num_kv_heads=lambda pc: hkd,
            get_head_size=lambda: dd,
        )
        return types.SimpleNamespace(
            model_config=target_mc,
            parallel_config=types.SimpleNamespace(),
            cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b", block_size=64),
            speculative_config=types.SimpleNamespace(
                draft_model_config=draft_mc,
                draft_parallel_config=None,
                kv_cache_dtype=spec_dtype,
            ),
        )

    def _cdiv(a, b):
        return (a + b - 1) // b

    cases = [
        # (name, hkt, dt, hkd, dd, mamba_page, spec_dtype, expected_d1)
        ("Qwen3.5-2B-auto", 2, 256, 4, 128, 1_085_440, "auto", 4 * 128 * 4),
        ("Qwen3.5-2B-fp8", 2, 256, 4, 128, 1_085_440, "fp8", 4 * 128 * 2),
        ("Ornith-9B-auto", 4, 256, 8, 128, 2_146_304, "auto", 8 * 128 * 4),
        ("Ornith-9B-fp8", 4, 256, 8, 128, 2_146_304, "fp8", 8 * 128 * 2),
        ("Qwen3.8-27B-auto", 4, 256, 8, 128, 3_207_168, "auto", 8 * 128 * 4),
        ("Qwen3.8-27B-fp8", 4, 256, 8, 128, 3_207_168, "fp8", 8 * 128 * 2),
    ]
    for name, hkt, dt, hkd, dd, mamba_page, spec_dt, d1_exp in cases:
        cfg = _make_cfg(hkt, dt, hkd, dd, spec_dt)
        eff_a1 = plugin._compute_hybrid_effective_page_size(cfg, "manifold_4b4b", mkv_cls)
        t1 = hkt * slot_size(dt, "manifold_4b4b", block_size=64)
        assert eff_a1 == max(t1, d1_exp), f"{name}: got eff_a1={eff_a1}"

        # Proxy returns exact eff_a1 for both target & draft 1-token probes
        proxy = plugin._make_fixed_page_backend_proxy(mkv_cls, eff_a1)
        t_probe = AttentionSpec(
            block_size=1, num_kv_heads=hkt, head_size=dt, dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.CUSTOM,
        )
        d_probe = AttentionSpec(
            block_size=1, num_kv_heads=hkd, head_size=dd, dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.CUSTOM,
        )
        assert proxy.customize_spec(t_probe).page_size_bytes == eff_a1
        assert proxy.customize_spec(d_probe).page_size_bytes == eff_a1

        # Simulate _align_hybrid_block_size + unify_kv_cache_spec_page_size
        init_bs = 64 * _cdiv(mamba_page, 64 * eff_a1)
        assert init_bs >= 320, f"{name}: block_size collapsed to {init_bs}"
        mpad = init_bs * eff_a1
        d_page = init_bs * d1_exp
        assert mpad == d_page, f"{name}: draft must have zero padding (mpad={mpad}, d_page={d_page})"
        # Splitting into kernel_block_size=64 keeps block_stride % ratio == 0
        ratio = init_bs // 64
        assert mpad % ratio == 0
        # Mamba page stays close to mamba_page (never 4.95 MiB coprime blowup!)
        assert mpad < mamba_page + 64 * eff_a1

    # LFM3-1.7B same-dtype (Dt=128, Dd=128, Hkt=4, Hkd=8): exact 2x LCM preserved
    lfm_cfg = _make_cfg(4, 128, 8, 128, None, non_causal=False)
    lfm_a1 = plugin._compute_hybrid_effective_page_size(lfm_cfg, "manifold_4b4b", mkv_cls)
    ss128 = slot_size(128, "manifold_4b4b", block_size=64)
    assert lfm_a1 == math.lcm(4 * ss128, 8 * ss128) == 8 * ss128


def test_align_heterogeneous_kv_block_size_hook_skip_layer0(monkeypatch):
    """Issue #6: Platform._align_heterogeneous_kv_block_size swaps non-Manifold
    backend_classes[0] (when layer 0 is skipped) to Manifold backend."""
    seen = {}

    class _FakePlat:
        @classmethod
        def _align_hybrid_block_size(cls, vllm_config, backend_cls):
            return backend_cls

        @classmethod
        def _align_heterogeneous_kv_block_size(cls, vllm_config, backend_cls):
            seen["backend_cls"] = backend_cls
            return backend_cls

    class _FakeEnum:
        _members = {}

        @classmethod
        def register(cls, name, val):
            m = types.SimpleNamespace(name=name, _name_=name, _value_=val, get_path=lambda: val)
            setattr(cls, name, m)
            cls._members[name] = m
            return m

    class _FakeFA:
        pass

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    cfg_pkg = types.ModuleType("vllm.config")
    cfg_pkg.__path__ = []
    cache_mod = types.ModuleType("vllm.config.cache")
    cache_mod.register_kv_cache_dtype = lambda name, handler: None
    cache_mod.KVQuantMode = types.SimpleNamespace(CUSTOM=15)
    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    attn_pkg = types.ModuleType("vllm.v1.attention")
    attn_pkg.__path__ = []
    backends_pkg = types.ModuleType("vllm.v1.attention.backends")
    backends_pkg.__path__ = []
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = _FakeEnum
    plat_pkg = types.ModuleType("vllm.platforms")
    plat_pkg.__path__ = []
    iface_mod = types.ModuleType("vllm.platforms.interface")
    iface_mod.Platform = _FakePlat

    for name, mod in {
        "vllm": vllm_pkg,
        "vllm.config": cfg_pkg,
        "vllm.config.cache": cache_mod,
        "vllm.v1": v1_pkg,
        "vllm.v1.attention": attn_pkg,
        "vllm.v1.attention.backends": backends_pkg,
        "vllm.v1.attention.backends.registry": reg_mod,
        "vllm.platforms": plat_pkg,
        "vllm.platforms.interface": iface_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)
    # Provide a fake MANIFOLD_BACKEND_CLASSES so this test runs with or without real vLLM
    fake_mkv_backend = type("FakeManifold4B4BBackend", (), {})
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.MANIFOLD_BACKEND_CLASSES = {"manifold_4b4b": fake_mkv_backend}
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setitem(sys.modules, "manifold_kv.vllm_attn_backend", fake_vab)

    res = plugin.register(force=True)
    assert res.ok
    cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b"),
        model_config=types.SimpleNamespace(use_mla=False),
    )
    _FakePlat._align_heterogeneous_kv_block_size(cfg, _FakeFA)
    assert seen["backend_cls"] is fake_mkv_backend

    # Non-manifold dtype preserves original backend_cls untouched
    cfg_auto = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="auto"),
        model_config=types.SimpleNamespace(use_mla=False),
    )
    _FakePlat._align_heterogeneous_kv_block_size(cfg_auto, _FakeFA)
    assert seen["backend_cls"] is _FakeFA


def test_metadata_builder_dtype_isolation_hook(monkeypatch):
    """Issue #5 / #5b: AttentionGroup.create_metadata_builders isolates per-layer
    cache_dtype for FlashInfer (fp8) & FlashAttention (auto) while preserving
    kv_cache_layout and keeping Manifold groups untouched."""
    observed = []

    class _FakeAttentionGroup:
        def __init__(self, backend, layer_names, kv_cache_spec):
            self.backend = backend
            self.layer_names = layer_names
            self.kv_cache_spec = kv_cache_spec

        def create_metadata_builders(self, vllm_config, device, *args, **kwargs):
            observed.append((
                self.backend.get_name(),
                vllm_config.cache_config.cache_dtype,
                vllm_config.cache_config.kv_cache_layout,
            ))

    class _FakeFI:
        @staticmethod
        def get_name():
            return "FLASHINFER"

        @staticmethod
        def is_ssm():
            return False

    class _FakeFA:
        @staticmethod
        def get_name():
            return "FLASH_ATTN"

        @staticmethod
        def is_ssm():
            return False

    class _FakeMKV:
        @staticmethod
        def get_name():
            return "MANIFOLD_KV"

        @staticmethod
        def is_ssm():
            return False

    worker_utils = types.ModuleType("vllm.v1.worker.utils")
    worker_utils.AttentionGroup = _FakeAttentionGroup
    backends_utils = types.ModuleType("vllm.v1.attention.backends.utils")
    backends_utils.get_kv_cache_dtype_from_layers = (
        lambda cfg, names: "fp8_e4m3" if "draft.0" in names else None
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", worker_utils)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.utils", backends_utils)

    plugin._install_metadata_builder_dtype_hook()
    vc = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(
            cache_dtype="manifold_4b4b", kv_cache_layout="LBNHC"
        )
    )

    g_fi = _FakeAttentionGroup(
        _FakeFI, ["draft.0"], types.SimpleNamespace(kv_quant_mode=types.SimpleNamespace(name="FP8_PER_TENSOR"))
    )
    g_fa = _FakeAttentionGroup(
        _FakeFA, ["skip.0"], types.SimpleNamespace(kv_quant_mode=types.SimpleNamespace(name="NONE"))
    )
    g_mkv = _FakeAttentionGroup(
        _FakeMKV, ["target.0"], types.SimpleNamespace(kv_quant_mode=types.SimpleNamespace(name="CUSTOM"))
    )
    g_fi.create_metadata_builders(vc, "cpu")
    g_fa.create_metadata_builders(vc, "cpu")
    g_mkv.create_metadata_builders(vc, "cpu")

    assert observed == [
        ("FLASHINFER", "fp8_e4m3", "LBNHC"),
        ("FLASH_ATTN", "auto", "LBNHC"),
        ("MANIFOLD_KV", "manifold_4b4b", "LBNHC"),
    ]
    # Original engine-wide vllm_config is never mutated
    assert vc.cache_config.cache_dtype == "manifold_4b4b"


def test_dflash_non_causal_hook_defaults_to_auto(monkeypatch):
    """Issue #2A: non-causal DFlash defaults to cache_dtype='auto' when
    speculative_config.kv_cache_dtype is None, preserving explicit overrides."""
    seen_dtypes = []

    def _fake_load_dflash(target_model, vllm_config):
        seen_dtypes.append(vllm_config.cache_config.cache_dtype)
        return "draft_model"

    class _FakeDFlashSpeculator:
        def __init__(self, vllm_config):
            self.vllm_config = vllm_config

        def load_draft_model(self, target_model, target_attn_layer_names):
            return dflash_spec_mod.load_dflash_model(target_model, self.vllm_config)

    q3d_mod = types.ModuleType("vllm.model_executor.models.qwen3_dflash")
    q3d_mod.dflash_has_any_non_causal = lambda hf: bool(getattr(hf, "non_causal", False))
    dflash_utils_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.dflash.utils")
    dflash_utils_mod.load_dflash_model = _fake_load_dflash
    dflash_spec_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.dflash.speculator")
    dflash_spec_mod.load_dflash_model = _fake_load_dflash
    dflash_spec_mod.DFlashSpeculator = _FakeDFlashSpeculator

    for name, mod in {
        "vllm.model_executor.models.qwen3_dflash": q3d_mod,
        "vllm.v1.worker.gpu.spec_decode.dflash.utils": dflash_utils_mod,
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator": dflash_spec_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    plugin._install_dflash_non_causal_hook()

    # 1. Target manifold_4b4b + DFlash non_causal + kv_cache_dtype=None:
    #    - With GIGAKV_NON_CAUSAL_NATIVE=1 (default): stays native manifold_4b4b
    #    - With GIGAKV_NON_CAUSAL_NATIVE=0: defaults cleanly to "auto"
    vc = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b"),
        speculative_config=types.SimpleNamespace(
            kv_cache_dtype=None,
            draft_model_config=types.SimpleNamespace(
                hf_config=types.SimpleNamespace(non_causal=True)
            ),
        ),
    )
    spec = _FakeDFlashSpeculator(vc)
    monkeypatch.delenv("GIGAKV_NON_CAUSAL_NATIVE", raising=False)
    assert spec.load_draft_model(None, set()) == "draft_model"
    assert seen_dtypes[-1] == "manifold_4b4b"

    monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "0")
    assert spec.load_draft_model(None, set()) == "draft_model"
    assert seen_dtypes[-1] == "auto"
    assert spec.vllm_config.cache_config.cache_dtype == "manifold_4b4b"

    # 2. Explicit speculative_config.kv_cache_dtype="fp8" -> untouched (target stays manifold_4b4b)
    vc_fp8 = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b"),
        speculative_config=types.SimpleNamespace(
            kv_cache_dtype="fp8",
            draft_model_config=types.SimpleNamespace(
                hf_config=types.SimpleNamespace(non_causal=True)
            ),
        ),
    )
    spec_fp8 = _FakeDFlashSpeculator(vc_fp8)
    spec_fp8.load_draft_model(None, set())
    assert seen_dtypes[-1] == "manifold_4b4b"


def test_load_model_hook_skips_non_manifold_layers_and_vlm_hybrid(monkeypatch):
    """#H4 + MTP BUG-1: _wrap_load_model attaches _mkv_* ONLY to manifold_* layers
    and resolves VLM config.text_config for hybrid detection."""
    import torch
    import torch.nn as nn

    class _Norm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))

    class _AttnLayer(nn.Module):
        def __init__(self, d, kv_dtype):
            super().__init__()
            self.head_size = d
            self.num_heads = 4
            self.num_kv_heads = 2
            self.kv_cache_dtype = kv_dtype

    class _Block(nn.Module):
        def __init__(self, d, kv_dtype):
            super().__init__()
            self.attn = _AttnLayer(d, kv_dtype)
            self.q_norm = _Norm(d)
            self.k_norm = _Norm(d)

    class _FakeVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(
                model_type="qwen3_5",
                text_config=types.SimpleNamespace(
                    layer_types=["linear_attention", "full_attention"],
                    partial_rotary_factor=0.25,
                    rope_parameters={"rope_theta": 1e7, "mrope_interleaved": True, "mrope_section": [11, 11, 10]},
                ),
            )
            self.absorbed_manifold_rv = True
            self.target_mkv = _Block(64, "manifold_4b4b")
            self.skip_auto = _Block(64, "auto")
            self.draft_fp8 = _Block(64, "fp8")

    class _FakeBaseLoader:
        def load_model(self, vllm_config, model_config):
            return _FakeVLM()

    class _FakeEnum:
        @classmethod
        def register(cls, name, val):
            m = types.SimpleNamespace(name=name, _name_=name, _value_=val, get_path=lambda: val)
            setattr(cls, name, m)
            return m

    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    cfg_pkg = types.ModuleType("vllm.config")
    cfg_pkg.__path__ = []
    cache_mod = types.ModuleType("vllm.config.cache")
    cache_mod.register_kv_cache_dtype = lambda name, handler: None
    cache_mod.KVQuantMode = types.SimpleNamespace(CUSTOM=15)
    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    attn_pkg = types.ModuleType("vllm.v1.attention")
    attn_pkg.__path__ = []
    backends_pkg = types.ModuleType("vllm.v1.attention.backends")
    backends_pkg.__path__ = []
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = _FakeEnum
    me_pkg = types.ModuleType("vllm.model_executor")
    me_pkg.__path__ = []
    ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
    ml_pkg.__path__ = []
    base_loader_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    base_loader_mod.BaseModelLoader = _FakeBaseLoader

    for name, mod in {
        "vllm": vllm_pkg,
        "vllm.config": cfg_pkg,
        "vllm.config.cache": cache_mod,
        "vllm.v1": v1_pkg,
        "vllm.v1.attention": attn_pkg,
        "vllm.v1.attention.backends": backends_pkg,
        "vllm.v1.attention.backends.registry": reg_mod,
        "vllm.model_executor": me_pkg,
        "vllm.model_executor.model_loader": ml_pkg,
        "vllm.model_executor.model_loader.base_loader": base_loader_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)

    res = plugin.register(force=True)
    assert res.ok
    vc = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b", block_size=64),
    )
    model = _FakeBaseLoader().load_model(vc, None)

    # Manifold layer gets QK-norm, RoPE, hybrid flag, absorbed_rv
    assert hasattr(model.target_mkv.attn, "_mkv_qk_norm")
    assert getattr(model.target_mkv.attn, "_mkv_is_hybrid", False) is True
    assert getattr(model.target_mkv.attn, "_mkv_absorbed_rv", False) is True
    assert model.target_mkv.attn._mkv_qk_norm[2] == 16  # 64 * 0.25 partial_rotary_factor

    # Non-Manifold layers (skip-layer & fp8 drafter) have ZERO _mkv_* attrs!
    for non_mkv_attn in (model.skip_auto.attn, model.draft_fp8.attn):
        leaked = [k for k in vars(non_mkv_attn) if k.startswith("_mkv_")]
        assert leaked == [], f"leaked _mkv_* attrs on non-Manifold layer: {leaked}"


def test_serve_default_kv_budget_never_calls_torch_cuda_mem_get_info(monkeypatch):
    """Issue #7: serve._default_kv_budget_gib never initializes CUDA in process 0."""
    import torch
    from manifold_kv import serve

    def _forbid_cuda(*args, **kwargs):
        raise AssertionError("torch.cuda.mem_get_info must not be called in launcher")

    monkeypatch.setattr(torch.cuda, "mem_get_info", _forbid_cuda)

    # 1. With mocked pynvml
    fake_pynvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetHandleByIndex=lambda idx: f"h{idx}",
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(free=24 * (1024**3)),
        nvmlShutdown=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    assert serve._default_kv_budget_gib(None) == 18.0

    # 2. Without pynvml -> falls back cleanly to 16.0 GiB without calling torch.cuda
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert serve._default_kv_budget_gib(None) == 16.0
    assert serve._default_kv_budget_gib(12.5) == 12.5
