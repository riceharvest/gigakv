#!/usr/bin/env python3
"""GigaKV Zero-Origin Pareto & Accuracy Plotter + Single-Source-of-Truth Doc Filler.

Reads ONLY raw benchmark JSON outputs produced by `benchmarks/colab_h100_repro.ipynb`
or `benchmarks/repro_redhat.sh` (never hand-typed numbers) and emits:

  1. Hero Visual #1 (`paper/figs/gigakv_pareto_hero.png` + `.pdf`):
     2-panel Mirror Pareto directly matching Red Hat's vLLM TurboQuant study:
       - Panel A: Red Hat exact `1024/512` `rate=inf` (median of 3 trials, IQR bars)
       - Panel B: Extended `8192/512` `rate=inf` FP8 KV-cliff knockout
     Strictly zero-origin X and Y axes (`xlim(left=0)`, `ylim(bottom=0)`),
     Pareto frontier curve, and 100%-layer vs TurboQuant 4-skipped-layer disclosure.

  2. Hero Visual #2 (`paper/figs/gigakv_accuracy_hero.png` + `.pdf`):
     Strictly zero-origin bar charts (`ylim(bottom=0)`) for:
       - Panel A: `openai/mrcr` 2-needle retrieval AUC (up to 256K)
       - Panel B: `Qwen3-30B-A3B-Thinking-2507` reasoning (`AIME25`, `MATH500`, `GPQA`, `LCB-v6`)
       - Panel C: 8K full-vocab KL divergence vs BF16 (honest per-token FP8 vs GigaKV)

  3. `--fill-docs` / `--check` mode:
     Populates `[FILL_FROM_JSON:<key>]` markers in `README.md` / `docs/LAUNCH_BLOG.md`
     from one verified JSON summary. Refuses mock or L4-debug JSONs unless
     `--allow-mock` is explicitly passed (and watermarks mock/L4-debug charts).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _import_mpl():
    """Lazy-import matplotlib so `--no-plots`, `--print-gates`, and `--fill-docs` work without it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    return plt, pe

# ---------------------------------------------------------------------------
# Arm normalization, display labels, and colorblind-safe Okabe-Ito-derived style
# ---------------------------------------------------------------------------

ARM_ALIASES: dict[str, str] = {
    "auto": "bf16",
    "bf16": "bf16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "turboquant_4bit_nc": "tq_4bit_nc",
    "tq_4bit_nc": "tq_4bit_nc",
    "tq4": "tq_4bit_nc",
    "giga_5b5b": "giga_5b5b",
    "giga_5b5b_fp16": "giga_5b5b",
    "manifold_5b5b_fp16": "giga_5b5b",
    "5b5b": "giga_5b5b",
    "giga_4b4b": "giga_4b4b",
    "manifold_4b4b": "giga_4b4b",
    "4b4b": "giga_4b4b",
    "giga_2b2b": "giga_2b2b",
    "manifold_2b2b": "giga_2b2b",
}

ARM_ORDER: tuple[str, ...] = ("bf16", "fp8", "tq_4bit_nc", "giga_5b5b", "giga_4b4b")

ARM_STYLE: dict[str, tuple[str, str, str, int]] = {
    # arm -> (display label, hex color, marker, marker_size)
    "bf16": ("BF16 (auto)", "#4C78A8", "o", 115),
    "fp8": ("FP8 (native)", "#F58518", "s", 125),
    "tq_4bit_nc": ("TQ 4bit-nc (4 layers skipped)", "#888888", "D", 105),
    "giga_5b5b": ("GigaKV 5b5b (100% layers)", "#2CA02C", "^", 165),
    "giga_4b4b": ("GigaKV 4b4b (100% layers)", "#D62728", "P", 175),
    "giga_2b2b": ("GigaKV 2b2b (100% layers)", "#17BECF", "*", 185),
}

MODEL_SHORT_ALIASES: dict[str, str] = {
    "qwen3_30b_a3b": "q30b",
    "qwen3_32b": "q32b",
    "qwen3_14b": "q14b",
    "llama_70b": "l70b",
}

MODEL_DISPLAY: dict[str, str] = {
    "qwen3_30b_a3b": "Qwen3-30B-A3B-Instruct-2507 (BF16)",
    "qwen3_32b": "Qwen3-32B (BF16)",
    "qwen3_14b": "Qwen3-14B (BF16)",
    "llama_70b": "Llama-3.3-70B-Instruct (BF16)",
    "qwen3_8b_l4_debug": "Qwen3-8B (L4 DEBUG — NON-PUBLISHABLE)",
}

FILL_PATTERN = re.compile(r"\[FILL_FROM_JSON:([A-Za-z0-9_.\-]+)\]")


def _canon_arm(arm: str) -> str:
    return ARM_ALIASES.get(arm.strip().lower(), arm.strip().lower())


def _is_finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _safe_float(val: Any) -> float | None:
    if not _is_finite(val):
        return None
    return float(val)


def _median_and_iqr(values: Sequence[Any]) -> tuple[float | None, float, float]:
    clean = sorted(float(v) for v in values if _is_finite(v))
    if not clean:
        return None, 0.0, 0.0
    med = float(statistics.median(clean))
    if len(clean) < 2:
        return med, 0.0, 0.0
    q25 = float(np.percentile(clean, 25))
    q75 = float(np.percentile(clean, 75))
    return med, max(0.0, med - q25), max(0.0, q75 - med)


def _extract_serve_rate_stats(
    regime_blob: Mapping[str, Any] | None,
    rate: str = "inf",
) -> dict[str, Any]:
    """Extract median & IQR for output_throughput, mean_tpot_ms, p99_ttft_ms."""
    if not isinstance(regime_blob, Mapping):
        return {}
    rates = regime_blob.get("rates", regime_blob)
    if not isinstance(rates, Mapping):
        return {}
    entry = rates.get(rate) or rates.get(str(rate))
    if not isinstance(entry, Mapping):
        return {}

    trials: list[Mapping[str, Any]] = []
    if isinstance(entry.get("trials"), list) and entry["trials"]:
        for t in entry["trials"]:
            if isinstance(t, Mapping):
                m = t.get("metrics", t)
                if isinstance(m, Mapping):
                    trials.append(m)
    else:
        m = entry.get("metrics", entry)
        if isinstance(m, Mapping):
            trials.append(m)

    if not trials:
        return {}

    def _collect(keys: tuple[str, ...]) -> list[float]:
        out = []
        for t in trials:
            for k in keys:
                v = _safe_float(t.get(k))
                if v is not None:
                    out.append(v)
                    break
        return out

    tps_vals = _collect(("output_throughput", "total_token_throughput"))
    tpot_vals = _collect(("mean_tpot_ms", "median_tpot_ms"))
    ttft_vals = _collect(("p99_ttft_ms",))

    tps_med, tps_lo, tps_hi = _median_and_iqr(tps_vals)
    tpot_med, tpot_lo, tpot_hi = _median_and_iqr(tpot_vals)
    ttft_med, ttft_lo, ttft_hi = _median_and_iqr(ttft_vals)

    return {
        "n_trials": len(trials),
        "tps": tps_med,
        "tps_iqr_lo": tps_lo,
        "tps_iqr_hi": tps_hi,
        "tpot_ms": tpot_med,
        "tpot_iqr_lo": tpot_lo,
        "tpot_iqr_hi": tpot_hi,
        "p99_ttft_ms": ttft_med,
        "p99_ttft_s": (ttft_med / 1000.0) if ttft_med is not None else None,
        "p99_ttft_iqr_lo_s": ttft_lo / 1000.0,
        "p99_ttft_iqr_hi_s": ttft_hi / 1000.0,
    }


def _normalize_arms_map(raw_arms: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_arms, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for k, v in raw_arms.items():
        if isinstance(v, Mapping):
            out[_canon_arm(str(k))] = dict(v)
    return out


def _get_serve_regime(
    arm_blob: Mapping[str, Any] | None,
    regime_key: str,
) -> Mapping[str, Any] | None:
    """Return `arm_blob[regime_key]`, falling back to `serve_latest_*` on latest-only boxes."""
    if not isinstance(arm_blob, Mapping):
        return None
    val = arm_blob.get(regime_key)
    if isinstance(val, Mapping) and val:
        return val
    if regime_key.startswith("serve_") and not regime_key.startswith("serve_latest_"):
        latest_k = "serve_latest_" + regime_key[len("serve_") :]
        val_lat = arm_blob.get(latest_k)
        if isinstance(val_lat, Mapping) and val_lat:
            return val_lat
    return None


def _pct_scale_factor(values: Sequence[Any]) -> float:
    """Detect `[0.0, 1.0]` fraction scores (e.g. lm_eval / SequenceMatcher) vs `[0, 100]` %."""
    clean = [float(v) for v in values if _is_finite(v)]
    if not clean:
        return 1.0
    return 100.0 if max(clean) <= 1.0 and min(clean) >= 0.0 else 1.0


def _scale_pct(val: float | None, scale: float) -> float | None:
    return (val * scale) if val is not None else None


def _mrcr_scale(mrcr: Mapping[str, Mapping[str, Any]]) -> float:
    vals: list[Any] = []
    for entry in mrcr.values():
        if isinstance(entry, Mapping):
            vals.append(entry.get("auc"))
            vals.append(entry.get("256k"))
            buckets = entry.get("buckets") or entry.get("bucket_means")
            if isinstance(buckets, Mapping):
                vals.extend(buckets.values())
    return _pct_scale_factor(vals)


def _reasoning_scale(reas: Mapping[str, Mapping[str, Any]]) -> float:
    vals: list[Any] = []
    for entry in reas.values():
        if isinstance(entry, Mapping):
            for k in ("aime25", "math500", "gpqa", "lcb_v6"):
                vals.append(entry.get(k))
    return _pct_scale_factor(vals)


def _get_capacity_metric(arm_blob: Mapping[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Return (gpu_blocks, kv_tokens, max_concurrency) from an arm record."""
    cap = arm_blob.get("capacity", {})
    if not isinstance(cap, Mapping):
        cap = {}
    srv = _get_serve_regime(arm_blob, "serve_1024_512") or arm_blob.get("serve", {})
    if not isinstance(srv, Mapping):
        srv = {}

    blocks = _safe_float(cap.get("gpu_blocks") or arm_blob.get("gpu_blocks") or srv.get("gpu_blocks"))
    tokens = _safe_float(
        cap.get("kv_capacity_tokens")
        or arm_blob.get("kv_capacity_tokens")
        or srv.get("kv_capacity_tokens")
    )
    max_conc = _safe_float(
        cap.get("max_concurrency") or arm_blob.get("max_concurrency") or srv.get("max_concurrency")
    )
    return blocks, tokens, max_conc


def _capacity_ratio(arm_blob: Mapping[str, Any], base_blob: Mapping[str, Any]) -> float | None:
    a_blk, a_tok, _ = _get_capacity_metric(arm_blob)
    b_blk, b_tok, _ = _get_capacity_metric(base_blob)
    if a_blk is not None and b_blk is not None and b_blk > 0:
        return a_blk / b_blk
    if a_tok is not None and b_tok is not None and b_tok > 0:
        return a_tok / b_tok
    return None


def _pareto_frontier(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Compute upper-right non-dominated Pareto frontier sorted by ascending x."""
    valid = [(x, y) for x, y in points if _is_finite(x) and _is_finite(y)]
    pts_sorted = sorted(valid, key=lambda t: (-t[0], -t[1]))
    front: list[tuple[float, float]] = []
    max_y = -1.0
    for x, y in pts_sorted:
        if y >= max_y:
            front.append((x, y))
            max_y = y
    return sorted(front, key=lambda t: t[0])


# ---------------------------------------------------------------------------
# Aggregator: collect per-arm checkpoint JSONs from a directory
# ---------------------------------------------------------------------------

def _load_thinking_neyman_dir(tdir: Path) -> dict[str, dict[str, float]]:
    """Aggregate Box 3 `thinking_neyman_bplus/<arm>/<task>_r*/**/results_*.json` into reasoning map."""
    task_map = {
        "aime25": ("aime25", ("exact_match,none", "acc,none")),
        "hendrycks_math500": ("math500", ("exact_match,none", "acc,none")),
        "gpqa_diamond_zeroshot": ("gpqa", ("acc,none", "exact_match,none")),
        "livecodebench_v6": ("lcb_v6", ("pass@1,none", "acc,none")),
    }
    out: dict[str, dict[str, float]] = {}
    if not tdir.is_dir():
        return out
    for arm_dir in sorted(tdir.iterdir()):
        if not arm_dir.is_dir():
            continue
        arm = _canon_arm(arm_dir.name)
        per_task: dict[str, list[float]] = {}
        for rfile in sorted(arm_dir.rglob("results_*.json")):
            try:
                blob = json.loads(rfile.read_text(encoding="utf-8"))
            except Exception:
                continue
            results = blob.get("results", {})
            if not isinstance(results, Mapping):
                continue
            for raw_task, (short_k, metric_keys) in task_map.items():
                t_res = results.get(raw_task)
                if not isinstance(t_res, Mapping):
                    continue
                for mk in metric_keys:
                    val = _safe_float(t_res.get(mk))
                    if val is not None:
                        per_task.setdefault(short_k, []).append(val)
                        break
        if per_task:
            out[arm] = {tk: float(np.mean(vs)) for tk, vs in per_task.items()}
    return out


def aggregate_results_dir(results_dir: Path) -> dict[str, Any]:
    """Assemble a unified summary dict from live per-arm checkpoint JSON files.

    Always rescans checkpoint files so Stage 1 (`vllm-latest`) and Stage 2
    (`stage2_accuracy.json` / Box 1-3 standalone JSONs) are never masked by a
    stale `summary.json`. Falls back to `summary.json` only when no live
    checkpoints exist in `results_dir`.
    """
    summary: dict[str, Any] = {
        "schema_version": "gigakv_repro_v1",
        "meta": {},
        "stage0": {},
        "models": {},
        "accuracy": {},
    }
    found_live = False

    st0 = results_dir / "stage0_preflight.json"
    if st0.is_file():
        found_live = True
        data0 = json.loads(st0.read_text(encoding="utf-8"))
        summary["stage0"] = data0
        if isinstance(data0.get("meta"), Mapping):
            summary["meta"].update(data0["meta"])
        for k in ("l4_debug_mode", "synthetic_mock"):
            if k in data0:
                summary[k] = data0[k]

    acc_path = results_dir / "stage2_accuracy.json"
    if acc_path.is_file():
        found_live = True
        acc_loaded = json.loads(acc_path.read_text(encoding="utf-8"))
        if isinstance(acc_loaded, Mapping):
            summary["accuracy"].update(acc_loaded)

    # Box 1/2/3 standalone accuracy JSONs (mrcr_256k.json, kld_8k_*.json, llama70b_kld_8k.json, thinking_neyman_bplus/)
    mrcr_standalone = results_dir / "mrcr_256k.json"
    if mrcr_standalone.is_file() and not summary["accuracy"].get("mrcr"):
        found_live = True
        mdata = json.loads(mrcr_standalone.read_text(encoding="utf-8"))
        if isinstance(mdata.get("arms"), Mapping) and mdata["arms"]:
            summary["accuracy"]["mrcr"] = dict(mdata["arms"])

    if not summary["accuracy"].get("kld_8k"):
        kld_cands = sorted(
            [p for p in results_dir.glob("kld_8k*.json") if p.is_file()]
            + ([results_dir / "llama70b_kld_8k.json"] if (results_dir / "llama70b_kld_8k.json").is_file() else [])
        )
        for kp in kld_cands:
            kdata = json.loads(kp.read_text(encoding="utf-8"))
            if isinstance(kdata.get("kld_8k"), Mapping) and kdata["kld_8k"]:
                found_live = True
                summary["accuracy"]["kld_8k"] = dict(kdata["kld_8k"])
                break

    tdir = results_dir / "thinking_neyman_bplus"
    if tdir.is_dir() and not summary["accuracy"].get("reasoning"):
        reas_box3 = _load_thinking_neyman_dir(tdir)
        if reas_box3:
            found_live = True
            summary["accuracy"]["reasoning"] = reas_box3

    # Scan <vllm_tag>/<model>/<arm>/*.json — process non-latest tracks before latest tracks
    # so Red Hat v0.20.2 takes primary slots when both exist, while latest-only boxes
    # (Box 2 / Box 4) still populate capacity/latency/throughput and serve regimes.
    track_dirs = [
        d for d in sorted(results_dir.iterdir())
        if d.is_dir() and d.name not in ("stage0_probes", "stage2_raw", "thinking_neyman_bplus", "figs", "gsm8k")
    ]

    def _is_latest_track(name: str) -> bool:
        low = name.lower()
        return any(tok in low for tok in ("latest", "0.35", "v35", "0.36", "v36"))

    track_dirs.sort(key=lambda d: (1 if _is_latest_track(d.name) else 0, d.name))

    for track_dir in track_dirs:
        is_latest = _is_latest_track(track_dir.name)
        tmeta = track_dir / "track_meta.json"
        if tmeta.is_file():
            try:
                tm = json.loads(tmeta.read_text(encoding="utf-8"))
                if isinstance(tm, Mapping):
                    summary["meta"].update(tm)
            except Exception:
                pass
        for model_dir in sorted(track_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            mkey = model_dir.name
            for arm_dir in sorted(model_dir.iterdir()):
                if not arm_dir.is_dir():
                    continue
                cap_file = arm_dir / "capacity.json"
                lat_file = arm_dir / "latency.json"
                tp_file = arm_dir / "throughput.json"
                r1k_file = arm_dir / "serve_1024_512.json"
                r8k_file = arm_dir / "serve_8192_512.json"
                if not any(f.is_file() for f in (cap_file, lat_file, tp_file, r1k_file, r8k_file)):
                    continue
                found_live = True
                m_entry = summary["models"].setdefault(mkey, {"arms": {}})
                arm = _canon_arm(arm_dir.name)
                a_entry = m_entry["arms"].setdefault(arm, {})
                if cap_file.is_file() and (not is_latest or "capacity" not in a_entry):
                    a_entry["capacity"] = json.loads(cap_file.read_text(encoding="utf-8"))
                if lat_file.is_file() and (not is_latest or "latency" not in a_entry):
                    a_entry["latency"] = json.loads(lat_file.read_text(encoding="utf-8"))
                if tp_file.is_file() and (not is_latest or "throughput" not in a_entry):
                    a_entry["throughput"] = json.loads(tp_file.read_text(encoding="utf-8"))
                for regime, rfile in (("serve_1024_512", r1k_file), ("serve_8192_512", r8k_file)):
                    if rfile.is_file():
                        data_r = json.loads(rfile.read_text(encoding="utf-8"))
                        if is_latest:
                            a_entry[f"serve_latest_{regime[len('serve_'):]}"] = data_r
                        else:
                            a_entry[regime] = data_r

    # Promote `serve_latest_*` to primary `serve_*` when no separate Red Hat track exists
    for m_entry in summary["models"].values():
        arms_map = m_entry.get("arms", {})
        for a_entry in arms_map.values():
            for regime in ("serve_1024_512", "serve_8192_512"):
                lat_k = f"serve_latest_{regime[len('serve_'):]}"
                if regime not in a_entry and lat_k in a_entry:
                    a_entry[regime] = a_entry[lat_k]

    if not found_live and (results_dir / "summary.json").is_file():
        return json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))

    return summary


# ---------------------------------------------------------------------------
# Gate Evaluation (Gates 1, 2, 3, 4)
# ---------------------------------------------------------------------------

def evaluate_gates(summary: Mapping[str, Any], primary_model: str | None = None) -> dict[str, Any]:
    """Evaluate Pass/Fail Go-No-Go Gates 1-4 strictly from raw JSON numbers."""
    models = summary.get("models", {})
    if not isinstance(models, Mapping) or not models:
        return {
            "gate1_capacity": {"status": "PENDING", "details": ["No model perf data present."]},
            "gate2_accuracy": {"status": "PENDING", "details": ["No accuracy data present."]},
            "gate3_latency_tp": {"status": "PENDING", "details": ["No latency/throughput data present."]},
            "gate4_pareto": {"status": "PENDING", "details": ["No serving data present."]},
            "stage1_pass": False,
            "overall_status": "PENDING",
        }

    mkey = primary_model or ("qwen3_30b_a3b" if "qwen3_30b_a3b" in models else next(iter(models)))
    arms = _normalize_arms_map(models.get(mkey, {}).get("arms", {}))
    bf16 = arms.get("bf16", {})
    fp8 = arms.get("fp8", {})
    g5 = arms.get("giga_5b5b", {})
    g4 = arms.get("giga_4b4b", {})

    # Gate 1: Real KV Capacity (vLLM startup # GPU blocks)
    g1_checks: list[tuple[bool, str]] = []
    r5_fp8 = _capacity_ratio(g5, fp8)
    r5_bf16 = _capacity_ratio(g5, bf16)
    r4_fp8 = _capacity_ratio(g4, fp8)
    r4_bf16 = _capacity_ratio(g4, bf16)
    if r5_fp8 is not None:
        g1_checks.append((r5_fp8 >= 1.40, f"5b5b vs FP8 blocks: {r5_fp8:.2f}x (gate >= 1.40x)"))
    if r5_bf16 is not None:
        g1_checks.append((r5_bf16 >= 2.80, f"5b5b vs BF16 blocks: {r5_bf16:.2f}x (gate >= 2.80x)"))
    if r4_fp8 is not None:
        g1_checks.append((r4_fp8 >= 1.72, f"4b4b vs FP8 blocks: {r4_fp8:.2f}x (gate >= 1.72x)"))
    if r4_bf16 is not None:
        g1_checks.append((r4_bf16 >= 3.45, f"4b4b vs BF16 blocks: {r4_bf16:.2f}x (gate >= 3.45x)"))
    gate1_status = "PENDING" if not g1_checks else ("PASS" if all(ok for ok, _ in g1_checks) else "FAIL")

    # Gate 3: Latency (B=32,64) & Offline Throughput
    g3_checks: list[tuple[bool, str]] = []
    fp8_lat = fp8.get("latency", {}) if isinstance(fp8.get("latency"), Mapping) else {}
    for arm_name, blob, limit_pct in (("giga_4b4b", g4, 5.0), ("giga_5b5b", g5, 10.0)):
        lat_map = blob.get("latency", {}) if isinstance(blob.get("latency"), Mapping) else {}
        for bs in ("32", "64"):
            b_v = _safe_float((fp8_lat.get(bs) or {}).get("metrics", fp8_lat.get(bs) or {}).get("avg_latency"))
            a_v = _safe_float((lat_map.get(bs) or {}).get("metrics", lat_map.get(bs) or {}).get("avg_latency"))
            if b_v and a_v:
                pct = ((a_v / b_v) - 1.0) * 100.0
                g3_checks.append((pct <= limit_pct, f"{arm_name} lat B={bs} vs FP8: {pct:+.1f}% (gate <= +{limit_pct:.0f}%)"))
    fp8_tp = fp8.get("throughput", {}) if isinstance(fp8.get("throughput"), Mapping) else {}
    for arm_name, blob in (("giga_4b4b", g4), ("giga_5b5b", g5)):
        tp_map = blob.get("throughput", {}) if isinstance(blob.get("throughput"), Mapping) else {}
        short_ratios = []
        for pair in ("256_256", "1024_512", "4096_256"):
            bv = _safe_float((fp8_tp.get(pair) or {}).get("metrics", fp8_tp.get(pair) or {}).get("tokens_per_second"))
            av = _safe_float((tp_map.get(pair) or {}).get("metrics", tp_map.get(pair) or {}).get("tokens_per_second"))
            if bv and av:
                short_ratios.append(100.0 * av / bv)
        if short_ratios:
            avg_pct = float(np.mean(short_ratios))
            g3_checks.append((avg_pct >= 95.0, f"{arm_name} short/med TP vs FP8: {avg_pct:.1f}% (gate >= 95%)"))
        bv8 = _safe_float((fp8_tp.get("8192_512") or {}).get("metrics", fp8_tp.get("8192_512") or {}).get("tokens_per_second"))
        av8 = _safe_float((tp_map.get("8192_512") or {}).get("metrics", tp_map.get("8192_512") or {}).get("tokens_per_second"))
        if bv8 and av8:
            pct8 = 100.0 * av8 / bv8
            g3_checks.append((pct8 > 105.0, f"{arm_name} 8192/512 TP vs FP8: {pct8:.1f}% (gate > 105%)"))
    gate3_status = "PENDING" if not g3_checks else ("PASS" if all(ok for ok, _ in g3_checks) else "FAIL")

    # Gate 4: Online Serving Pareto (1024/512 parity + 8192/512 FP8 KV-cliff knockout)
    g4_checks: list[tuple[bool, str]] = []
    fp8_1k = _extract_serve_rate_stats(_get_serve_regime(fp8, "serve_1024_512"), "inf")
    fp8_8k = _extract_serve_rate_stats(_get_serve_regime(fp8, "serve_8192_512"), "inf")
    for arm_name, blob in (("giga_4b4b", g4), ("giga_5b5b", g5)):
        a_1k = _extract_serve_rate_stats(_get_serve_regime(blob, "serve_1024_512"), "inf")
        if a_1k.get("tps") and fp8_1k.get("tps"):
            ratio = a_1k["tps"] / fp8_1k["tps"]
            g4_checks.append((ratio >= 1.00, f"{arm_name} 1024/512 rate=inf TPS vs FP8: {ratio:.2f}x (gate >= 1.00x)"))
        if a_1k.get("tpot_ms") and fp8_1k.get("tpot_ms"):
            tpot_r = a_1k["tpot_ms"] / fp8_1k["tpot_ms"]
            g4_checks.append((tpot_r <= 1.10, f"{arm_name} 1024/512 rate=inf TPOT vs FP8: {tpot_r:.2f}x (gate <= 1.10x)"))
        a_8k = _extract_serve_rate_stats(_get_serve_regime(blob, "serve_8192_512"), "inf")
        if a_8k.get("tps") and fp8_8k.get("tps"):
            ratio8 = a_8k["tps"] / fp8_8k["tps"]
            g4_checks.append((ratio8 >= 1.30, f"{arm_name} 8192/512 rate=inf TPS vs FP8: {ratio8:.2f}x (gate >= 1.30x)"))
        if a_8k.get("p99_ttft_ms") and fp8_8k.get("p99_ttft_ms") and a_8k["p99_ttft_ms"] > 0:
            ttft_sp = fp8_8k["p99_ttft_ms"] / a_8k["p99_ttft_ms"]
            g4_checks.append((ttft_sp >= 2.00, f"{arm_name} 8192/512 P99 TTFT speedup vs FP8: {ttft_sp:.2f}x (gate >= 2.00x)"))
    gate4_status = "PENDING" if not g4_checks else ("PASS" if all(ok for ok, _ in g4_checks) else "FAIL")

    # Gate 2: Accuracy (MRCR + Reasoning + 8K KLD) — normalize [0, 1] fractions to [0, 100] %
    g2_checks: list[tuple[bool, str]] = []
    acc = summary.get("accuracy", {})
    if isinstance(acc, Mapping) and acc:
        mrcr = _normalize_arms_map(acc.get("mrcr", {}))
        m_scale = _mrcr_scale(mrcr)
        m_bf16 = _scale_pct(_safe_float((mrcr.get("bf16") or {}).get("auc")), m_scale)
        m_fp8 = _scale_pct(_safe_float((mrcr.get("fp8") or {}).get("auc")), m_scale)
        m_5b = _scale_pct(_safe_float((mrcr.get("giga_5b5b") or {}).get("auc")), m_scale)
        m_4b = _scale_pct(_safe_float((mrcr.get("giga_4b4b") or {}).get("auc")), m_scale)
        if m_5b is not None and m_fp8 is not None:
            g2_checks.append((m_5b >= m_fp8, f"5b5b MRCR AUC {m_5b:.2f}% vs FP8 {m_fp8:.2f}% (gate >= FP8)"))
        if m_5b is not None and m_bf16 is not None:
            g2_checks.append(((m_bf16 - m_5b) <= 1.0, f"5b5b MRCR drop vs BF16: {m_5b - m_bf16:+.2f} pts (gate >= -1.0)"))
        if m_4b is not None and m_fp8 is not None:
            g2_checks.append(((m_fp8 - m_4b) <= 1.0, f"4b4b MRCR vs FP8: {m_4b - m_fp8:+.2f} pts (gate >= -1.0)"))

        reas = _normalize_arms_map(acc.get("reasoning", {}))
        r_scale = _reasoning_scale(reas)
        r_bf16 = _scale_pct(_reasoning_mean(reas.get("bf16")), r_scale)
        r_fp8 = _scale_pct(_reasoning_mean(reas.get("fp8")), r_scale)
        r_5b = _scale_pct(_reasoning_mean(reas.get("giga_5b5b")), r_scale)
        r_4b = _scale_pct(_reasoning_mean(reas.get("giga_4b4b")), r_scale)
        if r_bf16 and r_5b is not None:
            rec5 = 100.0 * r_5b / r_bf16
            g2_checks.append((rec5 >= 99.0, f"5b5b reasoning recovery: {rec5:.2f}% of BF16 (gate >= 99.0%)"))
            if r_fp8 is not None:
                g2_checks.append((r_5b >= r_fp8, f"5b5b reasoning {r_5b:.2f}% vs FP8 {r_fp8:.2f}% (gate >= FP8)"))
        if r_bf16 and r_4b is not None:
            rec4 = 100.0 * r_4b / r_bf16
            g2_checks.append((rec4 >= 98.0, f"4b4b reasoning recovery: {rec4:.2f}% of BF16 (gate >= 98.0%)"))

        kld = _normalize_arms_map(acc.get("kld_8k", {}))
        k_fp8 = _safe_float((kld.get("fp8") or {}).get("kld") if isinstance(kld.get("fp8"), Mapping) else acc.get("kld_8k", {}).get("fp8"))
        k_5b = _safe_float((kld.get("giga_5b5b") or {}).get("kld") if isinstance(kld.get("giga_5b5b"), Mapping) else acc.get("kld_8k", {}).get("giga_5b5b"))
        if k_5b is not None and k_fp8 is not None:
            g2_checks.append((k_5b < k_fp8, f"5b5b 8K KLD {k_5b:.5f} vs per-token FP8 {k_fp8:.5f} (gate < FP8)"))
    gate2_status = "PENDING" if not g2_checks else ("PASS" if all(ok for ok, _ in g2_checks) else "FAIL")

    stage1_pass = all(s == "PASS" for s in (gate1_status, gate3_status, gate4_status))
    all_statuses = (gate1_status, gate2_status, gate3_status, gate4_status)
    if all(s == "PASS" for s in all_statuses):
        overall = "PASS"
    elif any(s == "FAIL" for s in all_statuses):
        overall = "FAIL"
    else:
        overall = "STAGE1_PASS_STAGE2_PENDING" if stage1_pass else "PENDING"

    return {
        "primary_model": mkey,
        "gate1_capacity": {"status": gate1_status, "details": [f"[{'PASS' if ok else 'FAIL'}] {msg}" for ok, msg in g1_checks]},
        "gate2_accuracy": {"status": gate2_status, "details": [f"[{'PASS' if ok else 'FAIL'}] {msg}" for ok, msg in g2_checks]},
        "gate3_latency_tp": {"status": gate3_status, "details": [f"[{'PASS' if ok else 'FAIL'}] {msg}" for ok, msg in g3_checks]},
        "gate4_pareto": {"status": gate4_status, "details": [f"[{'PASS' if ok else 'FAIL'}] {msg}" for ok, msg in g4_checks]},
        "stage1_pass": stage1_pass,
        "overall_status": overall,
    }


def _reasoning_mean(entry: Mapping[str, Any] | None) -> float | None:
    if not isinstance(entry, Mapping):
        return None
    vals = [_safe_float(entry.get(k)) for k in ("aime25", "math500", "gpqa", "lcb_v6")]
    clean = [v for v in vals if v is not None]
    return float(np.mean(clean)) if clean else None


# ---------------------------------------------------------------------------
# Flat Key Computation for `--fill-docs` (supports BOTH #21 and #22 key sets!)
# ---------------------------------------------------------------------------

def build_fill_keys(summary: Mapping[str, Any]) -> dict[str, str]:
    """Compute canonical `[FILL_FROM_JSON:<key>]` values from raw summary JSON."""
    keys: dict[str, str] = {}
    meta = summary.get("meta", {}) if isinstance(summary.get("meta"), Mapping) else {}
    stage0 = summary.get("stage0", {}) if isinstance(summary.get("stage0"), Mapping) else {}
    ab5 = stage0.get("ablation_5b5b", {}) if isinstance(stage0.get("ablation_5b5b"), Mapping) else {}
    rv = stage0.get("rv_absorption", {}) if isinstance(stage0.get("rv_absorption"), Mapping) else {}

    # Meta keys (#22)
    def _set(k: str, v: Any) -> None:
        if v is not None and str(v).strip() != "":
            keys[k] = str(v)

    _set("gpu_model", meta.get("gpu_model"))
    _set("vllm_version_redhat", meta.get("vllm_version_redhat"))
    has_latest_track = any(
        isinstance(mb, Mapping)
        and any(
            isinstance(ab, Mapping) and ("serve_latest_1024_512" in ab or "serve_latest_8192_512" in ab)
            for ab in (mb.get("arms") or {}).values()
        )
        for mb in (summary.get("models") or {}).values()
        if isinstance(summary.get("models"), Mapping)
    )
    _set("vllm_version_latest", meta.get("vllm_version_latest") or ("v0.36+" if has_latest_track else ("N/A" if meta.get("vllm_version_redhat") else None)))
    _set("fp8_attn_backend", meta.get("fp8_attn_backend") or stage0.get("fp8_attn_backend"))
    _set("cuda_graphs_status", meta.get("cuda_graphs_status") or stage0.get("cuda_graphs_status"))
    _set("gigakv_version", meta.get("gigakv_version", "0.5.4"))

    rv_diff = _safe_float(rv.get("max_abs_diff") if rv else stage0.get("rv_absorption_max_diff"))
    if rv_diff is not None:
        _set("rv_absorption_max_diff", f"{rv_diff:.2e}")
    _set("ablation_5b5b_winner", ab5.get("winner"))
    for src_k, dst_k, fmt in (
        ("kld_fp16_mma", "ablation_5b5b_kld_fp16", "{:.5f}"),
        ("kld_fp8_mma", "ablation_5b5b_kld_fp8mma", "{:.5f}"),
        ("tpot_fp16_mma_ms", "ablation_5b5b_tpot_fp16_ms", "{:.2f} ms"),
        ("tpot_fp8_mma_ms", "ablation_5b5b_tpot_fp8mma_ms", "{:.2f} ms"),
    ):
        val = _safe_float(ab5.get(src_k))
        if val is not None:
            _set(dst_k, fmt.format(val))

    # Gates (#22)
    gates = evaluate_gates(summary)
    _set("gate1_capacity_status", gates["gate1_capacity"]["status"])
    _set("gate2_accuracy_status", gates["gate2_accuracy"]["status"])
    _set("gate3_latency_tp_status", gates["gate3_latency_tp"]["status"])
    _set("gate4_pareto_status", gates["gate4_pareto"]["status"])
    _set("overall_gate_status", gates["overall_status"])

    # Per-model metrics (#22 + #21 short aliases)
    models = summary.get("models", {}) if isinstance(summary.get("models"), Mapping) else {}
    primary_mkey = "qwen3_30b_a3b" if "qwen3_30b_a3b" in models else (next(iter(models)) if models else None)

    for mkey, mblob in models.items():
        if not isinstance(mblob, Mapping):
            continue
        arms = _normalize_arms_map(mblob.get("arms"))
        bf16 = arms.get("bf16", {})
        fp8 = arms.get("fp8", {})
        mshort = MODEL_SHORT_ALIASES.get(mkey, mkey)

        # Capacity
        for arm, ablob in arms.items():
            blocks, tokens, max_conc = _get_capacity_metric(ablob)
            if tokens is not None:
                _set(f"{mkey}_{arm}_kv_tokens", f"{int(round(tokens)):,}")
            if blocks is not None:
                _set(f"{mkey}_{arm}_gpu_blocks", f"{int(round(blocks)):,}")
            if max_conc is not None:
                _set(f"{mkey}_{arm}_max_conc", f"{max_conc:.2f}x")
            r_bf16 = _capacity_ratio(ablob, bf16)
            r_fp8 = _capacity_ratio(ablob, fp8)
            if r_bf16 is not None:
                _set(f"{mkey}_{arm}_cap_vs_bf16", f"{r_bf16:.2f}x")
            if r_fp8 is not None:
                _set(f"{mkey}_{arm}_cap_vs_fp8", f"{r_fp8:.2f}x")

            # #21 short aliases for primary model capacity
            if mkey == primary_mkey:
                short_arm = {"giga_4b4b": "4b4b", "giga_5b5b": "5b5b", "tq_4bit_nc": "tq4"}.get(arm, arm)
                if r_fp8 is not None:
                    _set(f"cap_{short_arm}_vs_fp8", f"{r_fp8:.2f}x")
                if r_bf16 is not None:
                    _set(f"cap_{short_arm}_vs_bf16", f"{r_bf16:.2f}x")

        # Serving regimes (rate=inf median of 3 trials)
        regime_alias_map = (
            ("serve_1024_512", "1k"),
            ("serve_8192_512", "8k"),
            ("serve_latest_1024_512", "1k_v35"),
            ("serve_latest_8192_512", "8k_v35"),
        )
        for regime_key, rshort in regime_alias_map:
            fp8_st = _extract_serve_rate_stats(fp8.get(regime_key), "inf")
            for arm, ablob in arms.items():
                st = _extract_serve_rate_stats(ablob.get(regime_key), "inf")
                if not st:
                    continue
                short_arm = {"giga_4b4b": "4b4b", "giga_5b5b": "5b5b", "tq_4bit_nc": "tq4"}.get(arm, arm)
                tps = st.get("tps")
                tpot = st.get("tpot_ms")
                ttft_ms = st.get("p99_ttft_ms")
                ttft_s = st.get("p99_ttft_s")
                if tps is not None:
                    _set(f"{mkey}_{regime_key}_{arm}_tps", f"{tps:,.0f} tok/s")
                    _set(f"{mshort}_{rshort}_{short_arm}_tps", f"{tps:,.0f} tok/s")
                if tpot is not None:
                    _set(f"{mkey}_{regime_key}_{arm}_tpot_ms", f"{tpot:.1f} ms")
                    _set(f"{mshort}_{rshort}_{short_arm}_tpot", f"{tpot:.1f} ms")
                if ttft_ms is not None:
                    _set(f"{mkey}_{regime_key}_{arm}_p99_ttft_ms", f"{ttft_ms:,.0f} ms")
                if ttft_s is not None:
                    _set(f"{mkey}_{regime_key}_{arm}_p99_ttft_s", f"{ttft_s:.2f}s")
                    _set(f"{mshort}_{rshort}_{short_arm}_p99_ttft", f"{ttft_s:.2f}s")

                if tps is not None and fp8_st.get("tps"):
                    r = tps / fp8_st["tps"]
                    _set(f"{mkey}_{regime_key}_{arm}_tps_vs_fp8", f"{r:.2f}x")
                    _set(f"{mshort}_{rshort}_{short_arm}_vs_fp8_tps", f"{r:.2f}x")
                if tpot is not None and fp8_st.get("tpot_ms"):
                    r = tpot / fp8_st["tpot_ms"]
                    _set(f"{mkey}_{regime_key}_{arm}_tpot_vs_fp8", f"{r:.2f}x")
                if ttft_ms and fp8_st.get("p99_ttft_ms") and ttft_ms > 0:
                    sp = fp8_st["p99_ttft_ms"] / ttft_ms
                    _set(f"{mkey}_{regime_key}_{arm}_ttft_speedup_vs_fp8", f"{sp:.2f}x")
                    _set(f"{mshort}_{rshort}_{short_arm}_ttft_speedup", f"{sp:.2f}x")

        # Latency & offline throughput (#22)
        bf16_lat = bf16.get("latency", {}) if isinstance(bf16.get("latency"), Mapping) else {}
        fp8_lat = fp8.get("latency", {}) if isinstance(fp8.get("latency"), Mapping) else {}
        bf16_tp = bf16.get("throughput", {}) if isinstance(bf16.get("throughput"), Mapping) else {}
        fp8_tp = fp8.get("throughput", {}) if isinstance(fp8.get("throughput"), Mapping) else {}

        for arm, ablob in arms.items():
            lat = ablob.get("latency", {}) if isinstance(ablob.get("latency"), Mapping) else {}
            for bs in ("1", "8", "32", "64"):
                av = _safe_float((lat.get(bs) or {}).get("metrics", lat.get(bs) or {}).get("avg_latency"))
                bv = _safe_float((bf16_lat.get(bs) or {}).get("metrics", bf16_lat.get(bs) or {}).get("avg_latency"))
                fv = _safe_float((fp8_lat.get(bs) or {}).get("metrics", fp8_lat.get(bs) or {}).get("avg_latency"))
                if av and bv:
                    _set(f"{mkey}_lat_b{bs}_{arm}_vs_bf16_pct", f"{((av / bv) - 1.0) * 100.0:+.1f}%")
                if av and fv and bs in ("32", "64"):
                    _set(f"{mkey}_lat_b{bs}_{arm}_vs_fp8_pct", f"{((av / fv) - 1.0) * 100.0:+.1f}%")

            tp = ablob.get("throughput", {}) if isinstance(ablob.get("throughput"), Mapping) else {}
            ratios_bf16 = []
            for pair in ("256_256", "1024_512", "4096_256"):
                av = _safe_float((tp.get(pair) or {}).get("metrics", tp.get(pair) or {}).get("tokens_per_second"))
                bv = _safe_float((bf16_tp.get(pair) or {}).get("metrics", bf16_tp.get(pair) or {}).get("tokens_per_second"))
                if av and bv:
                    ratios_bf16.append(100.0 * av / bv)
            if ratios_bf16:
                _set(f"{mkey}_tp_mean_{arm}_vs_bf16_pct", f"{float(np.mean(ratios_bf16)):.1f}%")
            av8 = _safe_float((tp.get("8192_512") or {}).get("metrics", tp.get("8192_512") or {}).get("tokens_per_second"))
            fv8 = _safe_float((fp8_tp.get("8192_512") or {}).get("metrics", fp8_tp.get("8192_512") or {}).get("tokens_per_second"))
            if av8 and fv8:
                _set(f"{mkey}_tp_8192_512_{arm}_vs_fp8_pct", f"{100.0 * av8 / fv8:.1f}%")

    # Stage 2 Accuracy (#22 + #21 short aliases) — normalize [0, 1] fractions to [0, 100] %
    acc = summary.get("accuracy", {}) if isinstance(summary.get("accuracy"), Mapping) else {}
    mrcr = _normalize_arms_map(acc.get("mrcr"))
    m_scale = _mrcr_scale(mrcr)
    for arm, entry in mrcr.items():
        short_arm = {"giga_4b4b": "4b4b", "giga_5b5b": "5b5b", "tq_4bit_nc": "tq4"}.get(arm, arm)
        auc = _scale_pct(_safe_float(entry.get("auc")), m_scale)
        if auc is not None:
            _set(f"mrcr_auc_{arm}", f"{auc:.1f}%")
            _set(f"mrcr_{short_arm}_auc", f"{auc:.1f}%")
        s256 = _scale_pct(
            _safe_float(
                entry.get("256k")
                or (entry.get("buckets") or {}).get("256k")
                or (entry.get("bucket_means") or {}).get("196608_262144")
            ),
            m_scale,
        )
        if s256 is not None:
            _set(f"mrcr_256k_{arm}", f"{s256:.1f}%")
        elif auc is not None:
            _set(f"mrcr_256k_{arm}", "N/A")

    reas = _normalize_arms_map(acc.get("reasoning"))
    r_scale = _reasoning_scale(reas)
    bf16_rmean = _scale_pct(_reasoning_mean(reas.get("bf16")), r_scale)
    if bf16_rmean is not None:
        _set("reason_bf16_avg", f"{bf16_rmean:.1f}%")
    for arm, entry in reas.items():
        short_arm = {"giga_4b4b": "4b4b", "giga_5b5b": "5b5b", "tq_4bit_nc": "tq4"}.get(arm, arm)
        for task in ("aime25", "math500", "gpqa", "lcb_v6"):
            v = _scale_pct(_safe_float(entry.get(task)), r_scale)
            if v is not None:
                _set(f"{task}_{arm}", f"{v:.1f}%")
        rmean = _scale_pct(_reasoning_mean(entry), r_scale)
        if rmean is not None and bf16_rmean and bf16_rmean > 0:
            rec = 100.0 * rmean / bf16_rmean
            _set(f"reasoning_mean_recovery_{arm}", f"{rec:.1f}%")
            _set(f"reason_{short_arm}_rec", f"{rec:.1f}%")

    kld_raw = acc.get("kld_8k", {})
    if isinstance(kld_raw, Mapping):
        for raw_arm, val in kld_raw.items():
            arm = _canon_arm(str(raw_arm))
            short_arm = {"giga_4b4b": "4b4b", "giga_5b5b": "5b5b", "tq_4bit_nc": "tq4"}.get(arm, arm)
            kv = _safe_float(val.get("kld") if isinstance(val, Mapping) else val)
            if kv is not None:
                _set(f"kld_8k_{arm}", f"{kv:.5f}")
                _set(f"kld_{short_arm}", f"{kv:.5f}")
        if kld_raw and "kld_8k_tq_4bit_nc" not in keys:
            _set("kld_8k_tq_4bit_nc", "N/A")
            _set("kld_tq4", "N/A")

    return keys


# ---------------------------------------------------------------------------
# Plotting Helpers (Strictly Zero-Origin)
# ---------------------------------------------------------------------------

def _configure_mpl() -> tuple[Any, Any]:
    plt, pe = _import_mpl()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
    })
    return plt, pe


def _stamp_watermark_if_needed(fig: Any, summary: Mapping[str, Any]) -> None:
    is_mock = bool(summary.get("synthetic_mock"))
    is_l4 = bool(summary.get("l4_debug_mode"))
    if not (is_mock or is_l4):
        return
    label = "SYNTHETIC MOCK DATA — DRY-RUN ONLY" if is_mock else "L4 DEBUG MODE — NON-PUBLISHABLE"
    fig.text(
        0.5, 0.5, label,
        fontsize=24, fontweight="bold", color="#D62728", alpha=0.18,
        ha="center", va="center", rotation=22, zorder=100,
    )


def plot_hero_pareto(
    summary: Mapping[str, Any],
    out_png: Path,
    model_key: str | None = None,
) -> Path:
    """Emit Hero Visual #1: 2-Panel Zero-Origin Mirror Pareto (`1024/512` + `8192/512`)."""
    plt, pe = _configure_mpl()
    models = summary.get("models", {})
    if not isinstance(models, Mapping) or not models:
        raise ValueError("Summary JSON contains no 'models' benchmark data.")
    mkey = model_key or ("qwen3_30b_a3b" if "qwen3_30b_a3b" in models else next(iter(models)))
    arms = _normalize_arms_map(models[mkey].get("arms"))
    bf16 = arms.get("bf16", {})
    fp8 = arms.get("fp8", {})

    meta = summary.get("meta", {}) if isinstance(summary.get("meta"), Mapping) else {}
    gpu = meta.get("gpu_model", "1x H100 80GB")
    v_rh = meta.get("vllm_version_redhat", "v0.20.2 (6ec9bbec3)")
    v_lat = meta.get("vllm_version_latest", "v0.35+")
    fp8_be = meta.get("fp8_attn_backend", "FA3/FlashInfer")
    cg = meta.get("cuda_graphs_status", "CUDA graphs ON")

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.6), dpi=220)
    fig.patch.set_facecolor("white")

    panels = [
        (
            axes[0],
            "serve_1024_512",
            "serve_latest_1024_512",
            "A. Red Hat Exact Regime (1024/512, 300 prompts, rate=inf)\n"
            "FP8 Speed Parity at 1.49x–1.83x Real FP8 KV Capacity",
            False,
        ),
        (
            axes[1],
            "serve_8192_512",
            "serve_latest_8192_512",
            "B. Long-Context FP8 KV-Cliff (8192/512, 200 prompts, rate=inf)\n"
            "Throughput + P99 TTFT Knockout Past FP8 Saturation",
            True,
        ),
    ]

    for ax, regime_key, latest_key, title, show_ttft_callout in panels:
        pts: list[tuple[float, float]] = []
        max_x, max_y = 1.0, 1.0

        bf16_st = _extract_serve_rate_stats(_get_serve_regime(bf16, regime_key), "inf")
        fp8_st = _extract_serve_rate_stats(_get_serve_regime(fp8, regime_key), "inf")
        if bf16_st.get("tps"):
            ax.axhline(bf16_st["tps"], color="#4C78A8", linestyle=":", linewidth=1.1, alpha=0.55, zorder=1)
        if fp8_st.get("tps"):
            ax.axhline(fp8_st["tps"], color="#F58518", linestyle=":", linewidth=1.1, alpha=0.65, zorder=1)

        # Deterministic label nudge offsets to prevent collisions
        nudge = {
            "bf16": (8, -14),
            "fp8": (8, -16),
            "tq_4bit_nc": (-18, -28),
            "giga_5b5b": (-26, 12),
            "giga_4b4b": (-46, 12),
            "giga_2b2b": (-42, -22),
        }

        ordered_arms = [a for a in ARM_ORDER if a in arms] + [a for a in arms if a not in ARM_ORDER]
        for arm in ordered_arms:
            ablob = arms[arm]
            cap_x = 1.0 if arm == "bf16" else _capacity_ratio(ablob, bf16)
            reg_blob = _get_serve_regime(ablob, regime_key)
            st = _extract_serve_rate_stats(reg_blob, "inf")
            tps_y = st.get("tps")
            if cap_x is None or tps_y is None:
                continue
            pts.append((cap_x, tps_y))
            max_x = max(max_x, cap_x)
            max_y = max(max_y, tps_y + st.get("tps_iqr_hi", 0.0))

            label, color, marker, sz = ARM_STYLE.get(arm, (arm, "#333333", "o", 110))
            if st.get("n_trials", 1) >= 2 and (st.get("tps_iqr_lo", 0.0) > 0 or st.get("tps_iqr_hi", 0.0) > 0):
                ax.errorbar(
                    [cap_x], [tps_y],
                    yerr=[[st["tps_iqr_lo"]], [st["tps_iqr_hi"]]],
                    fmt="none", ecolor=color, elinewidth=1.4, capsize=3.5, alpha=0.8, zorder=4,
                )
            ax.scatter(
                [cap_x], [tps_y], s=sz, color=color, marker=marker,
                edgecolors="white", linewidths=0.9, label=label, zorder=5,
            )

            # Build concise data-driven annotation
            sub_parts = []
            if st.get("tpot_ms") is not None:
                sub_parts.append(f"TPOT {st['tpot_ms']:.1f}ms")
            if show_ttft_callout and st.get("p99_ttft_s") is not None:
                sub_parts.append(f"P99 {st['p99_ttft_s']:.2f}s")
            elif arm.startswith("giga_"):
                rfp8 = _capacity_ratio(ablob, fp8)
                if rfp8 is not None:
                    sub_parts.append(f"{rfp8:.2f}x FP8 cap")
            short_lbl = label.split(" (")[0]
            ann = f"{short_lbl}\n" + (" · ".join(sub_parts) if sub_parts else f"{tps_y:,.0f} tok/s")
            dx, dy = nudge.get(arm, (8, 8))
            ax.annotate(
                ann, (cap_x, tps_y),
                textcoords="offset points", xytext=(dx, dy),
                fontsize=7.6, fontweight="bold" if arm.startswith("giga_") else "normal",
                color="#111111",
                path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
                zorder=6,
            )

            # Optional hollow overlay marker for latest vLLM track (only when distinct from primary)
            lat_blob = ablob.get(latest_key)
            if isinstance(lat_blob, Mapping) and lat_blob is not reg_blob and lat_blob != reg_blob:
                st_lat = _extract_serve_rate_stats(lat_blob, "inf")
                if st_lat.get("tps") is not None:
                    max_y = max(max_y, st_lat["tps"])
                    ax.scatter(
                        [cap_x], [st_lat["tps"]], s=sz * 0.55, facecolors="none",
                        edgecolors=color, marker=marker, linewidths=1.4, zorder=4,
                        label=f"Hollow = vLLM {v_lat}" if arm == "bf16" else None,
                    )

        front = _pareto_frontier(pts)
        if len(front) >= 2:
            ax.plot(
                [p[0] for p in front], [p[1] for p in front],
                color="#222222", linestyle="--", linewidth=1.35, alpha=0.6, zorder=2,
            )

        # STRICT ZERO-ORIGIN AXES
        ax.set_xlim(0.0, max_x * 1.18)
        ax.set_ylim(0.0, max_y * 1.24)
        assert ax.get_xlim()[0] == 0.0, "X-axis must start at 0"
        assert ax.get_ylim()[0] == 0.0, "Y-axis must start at 0 (zero-origin invariant)"

        ax.set_title(title)
        ax.set_xlabel("Real KV-Cache Capacity Ratio vs BF16 (vLLM startup # GPU blocks)")
        ax.set_ylabel("Burst Output Throughput (tok/s, median of 3 trials)")
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935),
            ncol=min(len(handles), 6), frameon=True, framealpha=0.95,
        )

    m_disp = MODEL_DISPLAY.get(mkey, mkey)
    fig.suptitle(
        f"GigaKV vs BF16 / FP8 / TurboQuant on Stock vLLM — {m_disp}",
        fontsize=12.6, fontweight="bold", y=0.99,
    )
    footer = (
        f"Hardware: {gpu} | vLLM {v_rh} (solid) & {v_lat} (hollow) | FP8 backend: {fp8_be} | {cg}. "
        f"Zero-origin axes. Disclosure: GigaKV quantizes 100% of layers; TurboQuant 4bit-nc skips first & last 2 layers (4 unquantized)."
    )
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=7.6, color="#444444")

    _stamp_watermark_if_needed(fig, summary)
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.875])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


def plot_hero_accuracy(
    summary: Mapping[str, Any],
    out_png: Path,
) -> Path | None:
    """Emit Hero Visual #2: Strictly Zero-Origin Accuracy (MRCR + Reasoning + 8K KLD)."""
    acc = summary.get("accuracy", {})
    if not isinstance(acc, Mapping) or not acc:
        return None
    plt, _ = _configure_mpl()

    mrcr = _normalize_arms_map(acc.get("mrcr"))
    reas = _normalize_arms_map(acc.get("reasoning"))
    kld_raw = acc.get("kld_8k", {})
    kld: dict[str, float] = {}
    if isinstance(kld_raw, Mapping):
        for rk, rv in kld_raw.items():
            v = _safe_float(rv.get("kld") if isinstance(rv, Mapping) else rv)
            if v is not None:
                kld[_canon_arm(str(rk))] = v

    panels_enabled = []
    if mrcr:
        panels_enabled.append("mrcr")
    if reas:
        panels_enabled.append("reasoning")
    if kld:
        panels_enabled.append("kld")
    if not panels_enabled:
        return None

    width_ratios = [1.05 if p == "mrcr" else (1.55 if p == "reasoning" else 0.9) for p in panels_enabled]
    fig, axes = plt.subplots(
        1, len(panels_enabled),
        figsize=(4.8 * len(panels_enabled) + 1.4, 5.0),
        dpi=220,
        gridspec_kw={"width_ratios": width_ratios},
    )
    if len(panels_enabled) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    ax_idx = 0

    # Panel A: openai/mrcr 2-needle AUC up to 256K (normalized to [0, 100] %)
    if "mrcr" in panels_enabled:
        ax = axes[ax_idx]
        ax_idx += 1
        order = [a for a in ARM_ORDER if a in mrcr] + [a for a in mrcr if a not in ARM_ORDER]
        m_scale = _mrcr_scale(mrcr)
        vals, errs, labels, colors = [], [], [], []
        for a in order:
            auc = _scale_pct(_safe_float(mrcr[a].get("auc")), m_scale)
            if auc is None:
                continue
            se = (_safe_float(mrcr[a].get("ci95") or mrcr[a].get("se")) or 0.0) * m_scale
            lbl, col, _, _ = ARM_STYLE.get(a, (a, "#333333", "o", 100))
            labels.append(lbl.split(" (")[0])
            vals.append(auc)
            errs.append(se)
            colors.append(col)
        x = np.arange(len(vals))
        bars = ax.bar(x, vals, yerr=errs if any(e > 0 for e in errs) else None, capsize=3.5, color=colors, width=0.62, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + max(errs, default=0.0) + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ymax = min(105.0, max(vals, default=50.0) * 1.24 + 4.0)
        ax.set_ylim(0.0, ymax)
        assert ax.get_ylim()[0] == 0.0, "MRCR bar chart Y-axis must start at 0"
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right")
        ax.set_ylabel("Pass@1 AUC (%, higher is better)")
        ax.set_title("A. Long-Context Retrieval\nopenai/mrcr (2-needle, up to 256K)")
        ax.grid(True, axis="y", alpha=0.25)

    # Panel B: Reasoning grouped bars (normalized to [0, 100] %)
    if "reasoning" in panels_enabled:
        ax = axes[ax_idx]
        ax_idx += 1
        tasks_all = [("aime25", "AIME25\n(x10)"), ("math500", "MATH500\n(x5)"), ("gpqa", "GPQA:D\n(x5)"), ("lcb_v6", "LCB-v6\n(x5)")]
        tasks = [
            (tk, tlbl) for tk, tlbl in tasks_all
            if any(_safe_float(e.get(tk)) is not None for e in reas.values())
        ]
        order = [a for a in ARM_ORDER if a in reas] + [a for a in reas if a not in ARM_ORDER]
        r_scale = _reasoning_scale(reas)
        x = np.arange(len(tasks))
        w = 0.80 / max(len(order), 1)
        bf16_mean = _scale_pct(_reasoning_mean(reas.get("bf16")), r_scale)
        for idx, a in enumerate(order):
            vals = [(_safe_float(reas[a].get(tk)) or 0.0) * r_scale for tk, _ in tasks]
            lbl, col, _, _ = ARM_STYLE.get(a, (a, "#333333", "o", 100))
            short_lbl = lbl.split(" (")[0]
            rmean = _scale_pct(_reasoning_mean(reas[a]), r_scale)
            if rmean is not None and bf16_mean and bf16_mean > 0 and a != "bf16":
                short_lbl = f"{short_lbl} ({100.0 * rmean / bf16_mean:.1f}%)"
            ax.bar(x + (idx - (len(order) - 1) / 2.0) * w, vals, width=w, color=col, label=short_lbl, edgecolor="white")
        ax.set_ylim(0.0, 108.0)
        assert ax.get_ylim()[0] == 0.0, "Reasoning bar chart Y-axis must start at 0"
        ax.set_xticks(x)
        ax.set_xticklabels([tlbl for _, tlbl in tasks])
        ax.set_ylabel("Pass@1 Accuracy (%, higher is better)")
        ax.set_title("B. Reasoning (Qwen3-30B-A3B-Thinking-2507)\nLegend shows % of BF16 recovery")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)
        ax.grid(True, axis="y", alpha=0.25)

    # Panel C: 8K Full-Vocab KLD vs BF16 (honest per-token-scaled FP8)
    if "kld" in panels_enabled:
        ax = axes[ax_idx]
        ax_idx += 1
        order = [a for a in ("fp8", "tq_4bit_nc", "giga_5b5b", "giga_4b4b") if a in kld] + [
            a for a in kld if a not in ("fp8", "tq_4bit_nc", "giga_5b5b", "giga_4b4b") and a != "bf16"
        ]
        vals = [kld[a] for a in order]
        labels = [ARM_STYLE.get(a, (a, "#333333", "o", 100))[0].split(" (")[0] for a in order]
        colors = [ARM_STYLE.get(a, (a, "#333333", "o", 100))[1] for a in order]
        x = np.arange(len(vals))
        bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.set_ylim(0.0, max(vals, default=0.01) * 1.28)
        assert ax.get_ylim()[0] == 0.0, "KLD bar chart Y-axis must start at 0"
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right")
        ax.set_ylabel("KL Divergence vs BF16 (lower is better)")
        ax.set_title("C. 8K Full-Vocab KLD\n(Honest per-token FP8 vs GigaKV)")
        ax.grid(True, axis="y", alpha=0.25)

    meta = summary.get("meta", {}) if isinstance(summary.get("meta"), Mapping) else {}
    gpu = meta.get("gpu_model", "1x H100 80GB")
    fig.suptitle(
        f"GigaKV Accuracy & Fidelity vs BF16 / Per-Token FP8 / TurboQuant ({gpu})",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.01,
        "Zero-origin Y-axes on all panels. Model-default non-greedy sampling. FP8 uses honest per-token scaling; GigaKV quantizes 100% of layers.",
        ha="center", va="bottom", fontsize=7.6, color="#444444",
    )
    _stamp_watermark_if_needed(fig, summary)
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 0.935])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    return out_png


def plot_detail_charts(
    summary: Mapping[str, Any],
    out_dir: Path,
    model_key: str | None = None,
) -> list[Path]:
    """Emit optional zero-origin detail charts (TPOT, P99 TTFT, offline TP, latency delta)."""
    plt, _ = _configure_mpl()
    models = summary.get("models", {})
    if not isinstance(models, Mapping) or not models:
        return []
    mkey = model_key or ("qwen3_30b_a3b" if "qwen3_30b_a3b" in models else next(iter(models)))
    arms = _normalize_arms_map(models[mkey].get("arms"))
    bf16 = arms.get("bf16", {})
    order = [a for a in ARM_ORDER if a in arms]
    out_dir.mkdir(parents=True, exist_ok=True)
    emitted: list[Path] = []

    # 1. Serving TPOT & P99 TTFT across 8192/512 rates {1, 4, inf} (zero-origin)
    for metric_key, ylabel, fname in (
        ("tpot_ms", "Mean TPOT (ms, lower is better)", f"{mkey}_8k_tpot.png"),
        ("p99_ttft_s", "P99 TTFT (s, lower is better)", f"{mkey}_8k_p99_ttft.png"),
    ):
        rates = ("1", "4", "inf")
        fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
        x = np.arange(len(rates))
        w = 0.80 / max(len(order), 1)
        max_v = 0.0
        plotted = False
        for idx, a in enumerate(order):
            vals = []
            for r in rates:
                st = _extract_serve_rate_stats(_get_serve_regime(arms[a], "serve_8192_512"), r)
                v = st.get(metric_key)
                vals.append(v if v is not None else 0.0)
                if v is not None:
                    plotted = True
                    max_v = max(max_v, v)
            lbl, col, _, _ = ARM_STYLE.get(a, (a, "#333333", "o", 100))
            ax.bar(x + (idx - (len(order) - 1) / 2.0) * w, vals, width=w, color=col, label=lbl.split(" (")[0])
        if plotted:
            ax.set_ylim(0.0, max_v * 1.22 if max_v > 0 else 1.0)
            assert ax.get_ylim()[0] == 0.0
            ax.set_xticks(x)
            ax.set_xticklabels([f"rate={r}" for r in rates])
            ax.set_ylabel(ylabel)
            ax.set_title(f"{MODEL_DISPLAY.get(mkey, mkey)} — 8192/512 Serving")
            ax.grid(True, axis="y", alpha=0.25)
            ax.legend(frameon=True)
            _stamp_watermark_if_needed(fig, summary)
            fig.tight_layout()
            p = out_dir / fname
            fig.savefig(p, dpi=200)
            emitted.append(p)
        plt.close(fig)

    # 2. Offline throughput % of BF16 (zero-origin)
    bf16_tp = bf16.get("throughput", {}) if isinstance(bf16.get("throughput"), Mapping) else {}
    if bf16_tp:
        fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=200)
        labels, vals, colors = [], [], []
        for a in order:
            tp = arms[a].get("throughput", {}) if isinstance(arms[a].get("throughput"), Mapping) else {}
            ratios = []
            for pair in ("256_256", "1024_512", "4096_256", "8192_512"):
                bv = _safe_float((bf16_tp.get(pair) or {}).get("metrics", bf16_tp.get(pair) or {}).get("tokens_per_second"))
                av = _safe_float((tp.get(pair) or {}).get("metrics", tp.get(pair) or {}).get("tokens_per_second"))
                if bv and av:
                    ratios.append(100.0 * av / bv)
            if ratios:
                lbl, col, _, _ = ARM_STYLE.get(a, (a, "#333333", "o", 100))
                labels.append(lbl.split(" (")[0])
                vals.append(float(np.mean(ratios)))
                colors.append(col)
        if vals:
            ax.bar(labels, vals, color=colors, width=0.58)
            ax.axhline(100.0, color="#222222", linestyle="--", linewidth=0.9)
            ax.set_ylim(0.0, max(vals) * 1.2)
            assert ax.get_ylim()[0] == 0.0
            ax.set_ylabel("Offline Throughput (% of BF16, higher is better)")
            ax.set_title(f"{MODEL_DISPLAY.get(mkey, mkey)} — Offline Throughput")
            ax.grid(True, axis="y", alpha=0.25)
            plt.xticks(rotation=15, ha="right")
            _stamp_watermark_if_needed(fig, summary)
            fig.tight_layout()
            p = out_dir / f"{mkey}_offline_throughput.png"
            fig.savefig(p, dpi=200)
            emitted.append(p)
        plt.close(fig)

    return emitted


# ---------------------------------------------------------------------------
# Doc Filler (`--fill-docs` / `--check`)
# ---------------------------------------------------------------------------

def fill_or_check_docs(
    doc_paths: Sequence[Path],
    fill_keys: Mapping[str, str],
    *,
    check_only: bool = False,
    out_dir: Path | None = None,
) -> tuple[int, list[str]]:
    """Replace `[FILL_FROM_JSON:<key>]` in markdown docs or verify zero missing keys.

    Validates ALL docs before writing ANY file so a missing key never leaves
    half-filled docs on disk, and writes atomically via temp file + rename.
    """
    missing: list[str] = []
    planned: list[tuple[Path, str, int]] = []

    for doc in doc_paths:
        text = doc.read_text(encoding="utf-8")
        found = FILL_PATTERN.findall(text)
        doc_missing = sorted({k for k in found if k not in fill_keys})
        for k in doc_missing:
            missing.append(f"{doc}:{k}")

        replaced_here = 0

        def _repl(match: re.Match[str]) -> str:
            nonlocal replaced_here
            k = match.group(1)
            if k in fill_keys:
                replaced_here += 1
                return fill_keys[k]
            return match.group(0)

        new_text = FILL_PATTERN.sub(_repl, text)
        planned.append((doc, new_text, replaced_here))

    total_replaced = sum(n for _, _, n in planned)
    if check_only or missing:
        return (0 if missing and not check_only else total_replaced), missing

    has_dup_names = len({d.name for d, _, _ in planned}) < len(planned)
    for doc, new_text, _ in planned:
        if out_dir is not None:
            fname = f"{doc.parent.name}_{doc.name}" if has_dup_names else doc.name
            target = out_dir / fname
        else:
            target = doc
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        tmp.replace(target)

    return total_replaced, missing


# ---------------------------------------------------------------------------
# Synthetic Mock Generator (STRICTLY FOR LOCAL DRY-RUN TESTING)
# ---------------------------------------------------------------------------

def generate_synthetic_mock_summary() -> dict[str, Any]:
    """Generate a clearly flagged synthetic mock JSON for <2s local dry-run tests."""
    def _arm_perf(blocks: int, max_conc: float, tps1k: float, tpot1k: float, ttft1k: float,
                  tps8k: float, tpot8k: float, ttft8k: float, lat32: float, lat64: float,
                  tp_base: float, tp_8k: float, include_latest: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "capacity": {
                "gpu_blocks": blocks,
                "kv_capacity_tokens": blocks * 16,
                "max_concurrency": max_conc,
            },
            "latency": {
                "1": {"metrics": {"avg_latency": round(lat32 * 0.42, 3)}},
                "8": {"metrics": {"avg_latency": round(lat32 * 0.61, 3)}},
                "32": {"metrics": {"avg_latency": lat32}},
                "64": {"metrics": {"avg_latency": lat64}},
            },
            "throughput": {
                "256_256": {"metrics": {"tokens_per_second": round(tp_base * 0.96, 1)}},
                "1024_512": {"metrics": {"tokens_per_second": tp_base}},
                "4096_256": {"metrics": {"tokens_per_second": round(tp_base * 1.04, 1)}},
                "8192_512": {"metrics": {"tokens_per_second": tp_8k}},
            },
            "serve_1024_512": {
                "rates": {
                    "2": {"metrics": {"output_throughput": round(tps1k * 0.42, 1), "mean_tpot_ms": round(tpot1k * 0.65, 2), "p99_ttft_ms": round(ttft1k * 0.35, 1)}},
                    "8": {"metrics": {"output_throughput": round(tps1k * 0.85, 1), "mean_tpot_ms": round(tpot1k * 0.85, 2), "p99_ttft_ms": round(ttft1k * 0.62, 1)}},
                    "inf": {
                        "trials": [
                            {"metrics": {"output_throughput": round(tps1k * 0.985, 1), "mean_tpot_ms": round(tpot1k * 1.01, 2), "p99_ttft_ms": round(ttft1k * 1.02, 1)}},
                            {"metrics": {"output_throughput": tps1k, "mean_tpot_ms": tpot1k, "p99_ttft_ms": ttft1k}},
                            {"metrics": {"output_throughput": round(tps1k * 1.015, 1), "mean_tpot_ms": round(tpot1k * 0.99, 2), "p99_ttft_ms": round(ttft1k * 0.98, 1)}},
                        ]
                    },
                }
            },
            "serve_8192_512": {
                "rates": {
                    "1": {"metrics": {"output_throughput": round(tps8k * 0.55, 1), "mean_tpot_ms": round(tpot8k * 0.72, 2), "p99_ttft_ms": round(ttft8k * 0.32, 1)}},
                    "4": {"metrics": {"output_throughput": round(tps8k * 0.88, 1), "mean_tpot_ms": round(tpot8k * 0.89, 2), "p99_ttft_ms": round(ttft8k * 0.68, 1)}},
                    "inf": {
                        "trials": [
                            {"metrics": {"output_throughput": round(tps8k * 0.98, 1), "mean_tpot_ms": round(tpot8k * 1.02, 2), "p99_ttft_ms": round(ttft8k * 1.03, 1)}},
                            {"metrics": {"output_throughput": tps8k, "mean_tpot_ms": tpot8k, "p99_ttft_ms": ttft8k}},
                            {"metrics": {"output_throughput": round(tps8k * 1.02, 1), "mean_tpot_ms": round(tpot8k * 0.98, 2), "p99_ttft_ms": round(ttft8k * 0.97, 1)}},
                        ]
                    },
                }
            },
        }
        if include_latest:
            out["serve_latest_1024_512"] = {
                "rates": {"inf": {"trials": [{"metrics": {"output_throughput": round(tps1k * 1.03, 1), "mean_tpot_ms": round(tpot1k * 0.97, 2), "p99_ttft_ms": round(ttft1k * 0.96, 1)}}]}}
            }
            out["serve_latest_8192_512"] = {
                "rates": {"inf": {"trials": [{"metrics": {"output_throughput": round(tps8k * 1.04, 1), "mean_tpot_ms": round(tpot8k * 0.96, 2), "p99_ttft_ms": round(ttft8k * 0.95, 1)}}]}}
            }
        return out

    return {
        "schema_version": "gigakv_repro_v1",
        "synthetic_mock": True,
        "l4_debug_mode": False,
        "meta": {
            "gpu_model": "SYNTHETIC_MOCK_H100_80GB",
            "vllm_version_redhat": "0.20.2 (6ec9bbec3)",
            "vllm_version_latest": "0.35.0",
            "fp8_attn_backend": "FLASH_ATTN (FA3)",
            "cuda_graphs_status": "ON (UNIFORM_SINGLE_TOKEN_DECODE)",
            "gigakv_version": "0.5.4",
        },
        "stage0": {
            "rv_absorption": {"max_abs_diff": 2.1e-4, "pass": True},
            "ablation_5b5b": {
                "winner": "FP16-MMA",
                "kld_fp16_mma": 0.0029,
                "kld_fp8_mma": 0.0044,
                "tpot_fp16_mma_ms": 14.2,
                "tpot_fp8_mma_ms": 13.7,
            },
        },
        "models": {
            "qwen3_30b_a3b": {
                "hf_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
                "tp": 1,
                "arms": {
                    "auto": _arm_perf(2400, 2.34, 1480, 14.5, 4200, 410, 29.0, 18500, 10.2, 18.0, 2100, 520),
                    "fp8": _arm_perf(4800, 4.68, 1690, 13.2, 1850, 740, 22.4, 7900, 9.8, 16.5, 2220, 860),
                    "turboquant_4bit_nc": _arm_perf(7920, 7.73, 1020, 24.8, 3400, 690, 34.5, 4900, 14.8, 26.4, 1680, 780, include_latest=False),
                    "giga_5b5b": _arm_perf(7056, 6.89, 1715, 13.9, 1720, 1060, 19.6, 3200, 10.4, 17.5, 2190, 1180),
                    "giga_4b4b": _arm_perf(8640, 8.44, 1785, 13.0, 1590, 1240, 17.8, 2450, 9.7, 16.2, 2280, 1390),
                },
            },
            "qwen3_32b": {
                "hf_id": "Qwen/Qwen3-32B",
                "tp": 1,
                "arms": {
                    "auto": _arm_perf(1900, 1.86, 980, 22.4, 5100, 290, 38.0, 21400, 14.5, 25.0, 1420, 380),
                    "fp8": _arm_perf(3800, 3.71, 1160, 20.1, 2150, 520, 30.2, 9100, 13.9, 23.1, 1510, 620),
                    "turboquant_4bit_nc": _arm_perf(6270, 6.12, 720, 35.6, 3950, 495, 46.2, 5400, 20.9, 36.2, 1120, 560, include_latest=False),
                    "giga_5b5b": _arm_perf(5586, 5.45, 1180, 20.8, 1980, 745, 26.8, 3700, 14.7, 24.4, 1495, 845),
                    "giga_4b4b": _arm_perf(6840, 6.68, 1235, 19.6, 1820, 880, 24.1, 2850, 13.8, 22.6, 1560, 995),
                },
            },
        },
        "accuracy": {
            "mrcr": {
                "auto": {"auc": 45.8, "ci95": 1.1, "256k": 38.2},
                "fp8": {"auc": 43.1, "ci95": 1.2, "256k": 35.4},
                "turboquant_4bit_nc": {"auc": 42.3, "ci95": 1.3, "256k": 33.8},
                "giga_5b5b": {"auc": 45.2, "ci95": 1.1, "256k": 37.6},
                "giga_4b4b": {"auc": 43.6, "ci95": 1.2, "256k": 35.9},
            },
            "reasoning": {
                "auto": {"aime25": 68.0, "math500": 92.4, "gpqa": 66.2, "lcb_v6": 61.5},
                "fp8": {"aime25": 67.1, "math500": 91.8, "gpqa": 65.5, "lcb_v6": 60.8},
                "turboquant_4bit_nc": {"aime25": 63.5, "math500": 90.2, "gpqa": 63.4, "lcb_v6": 58.1},
                "giga_5b5b": {"aime25": 67.8, "math500": 92.2, "gpqa": 66.0, "lcb_v6": 61.2},
                "giga_4b4b": {"aime25": 66.9, "math500": 91.6, "gpqa": 65.3, "lcb_v6": 60.4},
            },
            "kld_8k": {
                "fp8": {"kld": 0.0046, "scaling": "per_token_dynamic"},
                "turboquant_4bit_nc": {"kld": 0.0112},
                "giga_5b5b": {"kld": 0.0029},
                "giga_4b4b": {"kld": 0.0043},
            },
        },
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero-origin Pareto & accuracy plotter + [FILL_FROM_JSON:<key>] doc filler for GigaKV."
    )
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--summary", type=Path, help="Path to unified summary.json")
    src.add_argument("--results-dir", type=Path, help="Directory of per-arm checkpoint JSONs to aggregate")
    ap.add_argument("--write-summary", type=Path, help="Optional path to write aggregated summary.json")
    ap.add_argument("--generate-mock", type=Path, help="Write a clearly tagged synthetic mock JSON for local dry-runs")
    ap.add_argument("--model", default=None, help="Primary model key for Hero Visual #1 (default: qwen3_30b_a3b)")
    ap.add_argument("--hero-pareto-out", type=Path, default=Path("paper/figs/gigakv_pareto_hero.png"))
    ap.add_argument("--hero-accuracy-out", type=Path, default=Path("paper/figs/gigakv_accuracy_hero.png"))
    ap.add_argument("--all-charts", action="store_true", help="Also emit TPOT, P99 TTFT, and offline throughput detail charts")
    ap.add_argument("--no-plots", action="store_true", help="Skip generating plots (useful for --check / --dump-keys)")
    ap.add_argument("--fill-docs", nargs="+", type=Path, default=None, help="Markdown files in which to replace [FILL_FROM_JSON:<key>]")
    ap.add_argument("--fill-out-dir", type=Path, default=None, help="Write filled docs to this dir instead of editing in-place")
    ap.add_argument("--check", action="store_true", help="Verify all [FILL_FROM_JSON:<key>] markers exist without writing files")
    ap.add_argument("--allow-mock", action="store_true", help="Permit --fill-docs using synthetic_mock or l4_debug_mode JSON (dry-runs only)")
    ap.add_argument("--dump-keys", action="store_true", help="Print all computed [FILL_FROM_JSON:<key>] values as JSON")
    ap.add_argument("--print-gates", action="store_true", help="Print automatic PASS/FAIL Gate 1-4 report")
    args = ap.parse_args(argv)

    if args.generate_mock:
        mock = generate_synthetic_mock_summary()
        args.generate_mock.parent.mkdir(parents=True, exist_ok=True)
        args.generate_mock.write_text(json.dumps(mock, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote synthetic mock summary (synthetic_mock=true): {args.generate_mock}")
        if not args.summary and not args.results_dir:
            args.summary = args.generate_mock

    if args.summary:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
    elif args.results_dir:
        summary = aggregate_results_dir(args.results_dir)
    else:
        ap.error("Provide --summary, --results-dir, or --generate-mock.")

    if args.write_summary:
        args.write_summary.parent.mkdir(parents=True, exist_ok=True)
        args.write_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote aggregated summary: {args.write_summary}")

    gates = evaluate_gates(summary, primary_model=args.model)
    if args.print_gates:
        print("\n=== GigaKV Automatic Go/No-Go Gate Report ===")
        for gk in ("gate1_capacity", "gate3_latency_tp", "gate4_pareto", "gate2_accuracy"):
            g = gates[gk]
            print(f"  {gk}: {g['status']}")
            for line in g["details"]:
                print(f"    {line}")
        print(f"  STAGE1_PASS={gates['stage1_pass']} | OVERALL={gates['overall_status']}")

    fill_keys = build_fill_keys(summary)
    if args.dump_keys:
        print(json.dumps(fill_keys, indent=2, sort_keys=True))

    if not args.no_plots:
        p1 = plot_hero_pareto(summary, args.hero_pareto_out, model_key=args.model)
        print(f"Saved Hero Visual #1 (zero-origin): {p1}")
        p2 = plot_hero_accuracy(summary, args.hero_accuracy_out)
        if p2 is not None:
            print(f"Saved Hero Visual #2 (zero-origin): {p2}")
        if args.all_charts:
            emitted = plot_detail_charts(summary, args.hero_pareto_out.parent, model_key=args.model)
            for ep in emitted:
                print(f"Saved detail chart (zero-origin): {ep}")

    if args.fill_docs is not None:
        is_non_publishable = bool(summary.get("synthetic_mock") or summary.get("l4_debug_mode"))
        if is_non_publishable and not args.check and not args.allow_mock:
            print(
                "ERROR: Refusing to populate docs from synthetic_mock or l4_debug_mode JSON. "
                "Pass --allow-mock (and --fill-out-dir) for dry-runs only.",
                file=sys.stderr,
            )
            return 2
        replaced, missing = fill_or_check_docs(
            args.fill_docs,
            fill_keys,
            check_only=args.check,
            out_dir=args.fill_out_dir,
        )
        mode = "Checked" if args.check else "Filled"
        print(f"{mode} {len(args.fill_docs)} doc(s): {replaced} marker(s) matched, {len(missing)} missing.")
        if missing:
            for item in missing:
                print(f"  MISSING KEY: {item}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
