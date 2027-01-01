"""`gigakv-serve` (compat alias `manifold-kv-serve`) -- pick a GigaKV KV-cache dtype and hand off to vLLM.

Thirty seconds on stock vLLM::

    pip install 'gigakv[vllm]'
    gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_4b4b --profile enterprise

This launcher is deliberately thin: it validates `--kv-cache-dtype` against the
presets that ship in :mod:`manifold_kv.layout`, exports `MANIFOLD_KV=<preset>`
(the knob the in-tree backend reads), then execs vLLM's own CLI -- see
:func:`main`.  Nothing about model loading, batching or the HTTP server is
reimplemented here.

``--help`, `--list-kv-cache-dtypes` and `--dry-run` all work with **no vLLM
installed**; a real launch without vLLM prints an install hint and exits 2
instead of raising `ModuleNotFoundError`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from . import __version__
from .plugin import (
    DTYPE_ENV_VAR,
    INSTALL_HINT,
    apply_profile,
    available_profiles,
    describe_dtypes,
    format_kv_capacity_report,
    have_vllm,
    kv_capacity_report,
    normalize_dtype,
    preset_name_for_dtype,
    supported_dtypes,
)

PROG = "gigakv-serve"

DEFAULT_DTYPE = "giga_4b4b"

#: Where vLLM's console entry point lives, in preference order.
_VLLM_CLI_MODULES = ("vllm.entrypoints.cli.main",)

_EPILOG = """\
examples:
  gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --profile enterprise
  gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_5b5b --profile enterprise
  gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_4b4b --port 8000
  gigakv-serve --list-kv-cache-dtypes
  gigakv-serve --dry-run Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_2b2b

profiles: %s
presets: %s
""" % (", ".join(available_profiles()), ", ".join(supported_dtypes()))


def build_parser() -> argparse.ArgumentParser:
    """Argument parser; every flag is pass-through apart from the dtype handling."""
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Launch vLLM with a ManifoldKV KV cache (out-of-tree plugin).",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
    )
    parser.add_argument(
        "--version", action="version", version="%s %s" % (PROG, __version__)
    )
    parser.add_argument(
        "--profile",
        choices=available_profiles(),
        default=None,
        help="1-flag serving profile (e.g. enterprise, agent-parallel-longctx)",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        dest="kv_cache_dtype",
        default=None,
        metavar="DTYPE",
        help="ManifoldKV preset to store K/V in (default: %s; env %s)"
        % (DEFAULT_DTYPE, DTYPE_ENV_VAR),
    )
    parser.add_argument(
        "--list-kv-cache-dtypes",
        action="store_true",
        help="print the ManifoldKV presets and their byte accounting, then exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the vLLM command line that would run, then exit (works without vLLM)",
    )
    parser.add_argument(
        "--anchor-page-16",
        action="store_true",
        help="enable APC-safe P=16 Causal Anchor-Page mode (M=4, 4x smaller tail)",
    )
    parser.add_argument(
        "--skip-l0-keys",
        action="store_true",
        help="keep Layer-0 keys unquantized (guarded against hybrid LCM blowup)",
    )
    parser.add_argument(
        "--value-coherence",
        action="store_true",
        help="enable online per-block Value-coherence scaling c_b* (Prop. 1(3))",
    )
    parser.add_argument(
        "--dual-band-dc",
        action="store_true",
        help="enable FP64-reanchored Dual-Band DC fast-band pre-RoPE carrier",
    )
    parser.add_argument(
        "--auto-demote",
        action="store_true",
        help="enable automatic KV-pressure ManifoldNestedDemotionController (K4V4->K4V2->K2V2)",
    )
    parser.add_argument(
        "--demote-high-water",
        type=float,
        default=None,
        help="KV occupancy high-water mark for automatic demotion (default: 0.85)",
    )
    parser.add_argument(
        "--protected-recent-turns",
        type=int,
        default=None,
        help="recent turns strictly kept at K4V4 under auto-demotion (default: 8)",
    )
    parser.add_argument(
        "--protected-recent-pages",
        type=int,
        default=None,
        help="recent pages strictly kept at K4V4 under auto-demotion (default: 32)",
    )
    parser.add_argument(
        "--max-demote-tier",
        choices=("k4v2", "k2v2"),
        default=None,
        help="deepest auto-demotion tier: k4v2 (default, keeps Keys at 4-bit) or k2v2 (emergency 2-bit Keys)",
    )
    parser.add_argument(
        "--absorbed-rv",
        action="store_true",
        help="skip online V/O rotation GEMMs when R_v/R_v^T is pre-absorbed into W_V/W_O (e.g. Frank)",
    )
    parser.add_argument(
        "--kv-budget-gib",
        type=float,
        default=None,
        help="KV-cache VRAM budget (GiB) for capacity/concurrency headroom printout",
    )
    parser.add_argument(
        "--rotation",
        choices=("haar", "rht2"),
        default=None,
        help="rotation transform: dense Haar (default) or fast O(D log D) RHT2",
    )
    parser.add_argument(
        "model", nargs="?", metavar="MODEL", help="model path or Hugging Face repo id"
    )
    return parser


def _probe_model_kv_geometry(model: str) -> Tuple[int, int, int]:
    """Best-effort local `config.json` probe returning `(num_layers, num_kv_heads, head_dim)`."""
    cfg_path: Optional[Path] = None
    p = Path(model)
    if p.is_dir() and (p / "config.json").is_file():
        cfg_path = p / "config.json"
    elif p.is_file() and p.name == "config.json":
        cfg_path = p
    if cfg_path is not None:
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            n_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 32)
            n_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 32)
            n_kv = int(cfg.get("num_key_value_heads") or n_heads)
            head_dim = int(
                cfg.get("head_dim")
                or (int(cfg.get("hidden_size", 4096)) // max(1, n_heads))
            )
            return n_layers, n_kv, head_dim
        except Exception:
            pass
    return 32, 8, 128


def _default_kv_budget_gib(explicit_gib: Optional[float]) -> float:
    """Query free GPU VRAM without initializing a PyTorch CUDA context in process 0
    (which would force `spawn` multiprocessing and waste ~300-500 MB VRAM).
    """
    if explicit_gib is not None and explicit_gib > 0:
        return float(explicit_gib)
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        try:
            dev_idx = 0
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if vis:
                first = vis.split(",")[0].strip()
                if first.isdigit():
                    dev_idx = int(first)
            handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return max(1.0, round(0.75 * float(mem.free) / (1024.0 ** 3), 2))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    return 16.0


def build_vllm_argv(model: str, dtype: str, extra: Sequence[str]) -> List[str]:
    """The argv handed to vLLM's CLI (without the executable)."""
    return ["serve", model, "--kv-cache-dtype", dtype, *extra]


def _print_dtype_table() -> int:
    print("ManifoldKV kv_cache_dtypes (v2 B=64 wire format; K+V bytes per head/token)")
    print(
        "%-24s %3s %3s %10s %14s %10s"
        % ("dtype", "K", "V", "bpw/coord", "B/head/token", "vs BF16")
    )
    for row in describe_dtypes():
        print(
            "%-24s %3d %3d %10.3f %14.1f %9.3fx"
            % (
                row["dtype"],
                row["k_bits"],
                row["v_bits"],
                row["bits_per_coordinate"],
                row["bytes_per_head_per_token"],
                row["compression_ratio"],
            )
        )
    return 0


def _launch(argv: List[str], dtype: str) -> int:
    """Run vLLM's CLI with `argv`; returns a process exit status, never tracebacks."""
    os.environ[DTYPE_ENV_VAR] = dtype

    # 1. Preferred: call vLLM's CLI in-process so the plugin entry point and any
    #    --kv-cache-dtype validation happen exactly as in `vllm serve`.
    for mod_path in _VLLM_CLI_MODULES:
        try:
            import importlib

            cli = importlib.import_module(mod_path)
        except Exception:  # noqa: BLE001 - fall through to the console script
            continue
        entry = getattr(cli, "main", None)
        if callable(entry):
            try:
                rc = entry(argv)
            except SystemExit as exc:  # argparse inside vLLM
                return int(exc.code or 0)
            return int(rc or 0)

    # 2. Fall back to the `vllm` console script if it is on PATH.
    exe = shutil.which("vllm")
    if exe:
        os.execv(exe, [exe, *argv])  # pragma: no cover - replaces this process

    # 3. Last resort: the module form.
    try:
        import vllm.entrypoints.cli.main  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - never traceback at the user
        print("%s (%s)" % (INSTALL_HINT, exc), file=sys.stderr)
        print(
            "hint: pip install 'gigakv[vllm]'  (or: uv pip install 'gigakv[vllm]')",
            file=sys.stderr,
        )
        return 2
    os.execv(  # pragma: no cover - replaces this process
        sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *argv]
    )
    return 2  # unreachable


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for both `manifold-kv-serve` and `python -m manifold_kv.serve`."""
    args = list(sys.argv[1:] if argv is None else argv)

    # `--` is the conventional separator; argparse.REMAINDER keeps a literal "--".
    if "--" in args:
        args.remove("--")

    parser = build_parser()
    # Unknown flags (--port, --tensor-parallel-size, ...) are passed straight to
    # `vllm serve` in the order the user wrote them.
    ns, vllm_passthrough = parser.parse_known_args(args)

    if ns.list_kv_cache_dtypes:
        return _print_dtype_table()

    target_env: dict[str, str] | os._Environ[str] = (
        dict(os.environ) if ns.dry_run else os.environ
    )

    profile_info: Optional[dict[str, Any]] = None
    if ns.profile is not None:
        try:
            profile_info = apply_profile(
                ns.profile,
                environ=target_env,
                kv_cache_dtype_override=ns.kv_cache_dtype,
            )
        except ValueError as exc:
            print("error: %s" % exc, file=sys.stderr)
            print("presets: %s" % ", ".join(supported_dtypes()), file=sys.stderr)
            return 2
        raw_dtype = str(profile_info["kv_cache_dtype"])
    else:
        raw_dtype = (
            ns.kv_cache_dtype
            or target_env.get("GIGAKV_DTYPE")
            or target_env.get("GIGA_KV")
            or target_env.get(DTYPE_ENV_VAR)
            or DEFAULT_DTYPE
        )

    try:
        dtype = preset_name_for_dtype(raw_dtype)
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        print("presets: %s" % ", ".join(supported_dtypes()), file=sys.stderr)
        return 2

    if not ns.model:
        parser.error("MODEL is required unless --list-kv-cache-dtypes/--dry-run is used")
    assert ns.model is not None

    if ns.anchor_page_16:
        target_env["VLLM_MANIFOLD_ANCHOR_PAGE_16"] = "1"
    if ns.skip_l0_keys:
        target_env["MANIFOLD_KV_SKIP_L0_KEYS"] = "1"
    if ns.value_coherence:
        target_env["VLLM_MANIFOLD_VALUE_COHERENCE"] = "1"
    if ns.dual_band_dc:
        target_env["VLLM_MANIFOLD_DUAL_BAND_DC"] = "1"
    if ns.auto_demote:
        target_env["VLLM_MANIFOLD_AUTO_DEMOTE"] = "1"
    if ns.demote_high_water is not None:
        target_env["VLLM_MANIFOLD_DEMOTE_HIGH_WATER"] = str(ns.demote_high_water)
    if ns.protected_recent_turns is not None:
        target_env["VLLM_MANIFOLD_PROTECTED_RECENT_TURNS"] = str(ns.protected_recent_turns)
    if ns.protected_recent_pages is not None:
        target_env["VLLM_MANIFOLD_PROTECTED_RECENT_PAGES"] = str(ns.protected_recent_pages)
    if ns.max_demote_tier is not None:
        target_env["VLLM_MANIFOLD_MAX_DEMOTE_TIER"] = ns.max_demote_tier
        target_env["VLLM_MANIFOLD_ALLOW_K2_DEMOTE"] = "1" if ns.max_demote_tier == "k2v2" else "0"
        if profile_info is not None:
            profile_info["env"]["VLLM_MANIFOLD_MAX_DEMOTE_TIER"] = ns.max_demote_tier
            profile_info["env"]["VLLM_MANIFOLD_ALLOW_K2_DEMOTE"] = target_env["VLLM_MANIFOLD_ALLOW_K2_DEMOTE"]
    if ns.absorbed_rv:
        target_env["MANIFOLD_KV_ABSORBED_RV"] = "1"
    if ns.rotation is not None:
        target_env["VLLM_MANIFOLD_ROTATION"] = ns.rotation

    vllm_argv = build_vllm_argv(ns.model, dtype, vllm_passthrough)
    if profile_info is not None or not ns.dry_run:
        n_layers, n_kv_heads, head_dim = _probe_model_kv_geometry(ns.model)
        budget_gib = _default_kv_budget_gib(ns.kv_budget_gib)
        rep = kv_capacity_report(
            dtype,
            num_layers=n_layers,
            num_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_budget_gib=budget_gib,
        )
        if profile_info is not None:
            print(
                format_kv_capacity_report(
                    rep, profile=profile_info["profile"], env=target_env
                )
            )
    if ns.dry_run:
        if profile_info is not None:
            env_prefix = " ".join(
                "%s=%s" % (k, _shell_quote(str(v)))
                for k, v in profile_info["env"].items()
            )
            print(
                "%s vllm %s"
                % (env_prefix, " ".join(_shell_quote(a) for a in vllm_argv))
            )
        else:
            print(
                "%s=%s vllm %s"
                % (DTYPE_ENV_VAR, dtype, " ".join(_shell_quote(a) for a in vllm_argv))
            )
        return 0

    if not have_vllm():
        print(INSTALL_HINT, file=sys.stderr)
        print("presets: %s" % ", ".join(supported_dtypes()), file=sys.stderr)
        return 2

    if profile_info is None:
        n_layers, n_kv_heads, head_dim = _probe_model_kv_geometry(ns.model)
        budget_gib = _default_kv_budget_gib(ns.kv_budget_gib)
        rep = kv_capacity_report(
            dtype,
            num_layers=n_layers,
            num_kv_heads=n_kv_heads,
            head_dim=head_dim,
            kv_budget_gib=budget_gib,
        )
        print(format_kv_capacity_report(rep, env=os.environ))

    return _launch(vllm_argv, dtype)


def _shell_quote(arg: str) -> str:
    """Quote `arg` for display only."""
    if arg and all(c.isalnum() or c in "-_/=.:,@" for c in arg):
        return arg
    return "'%s'" % arg.replace("'", "'\\''")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
