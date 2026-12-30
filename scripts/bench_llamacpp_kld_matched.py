#!/usr/bin/env python3
"""bench_llamacpp_kld_matched.py — Matched-backend WikiText-2 PPL + KLD study in llama.cpp.

Uses `-nkvo -fa on` on ALL KV cache types (including `f16`) so every type runs on
the exact same CPU FlashAttention KV backend with Vulkan1 (Intel Arc Pro B70) GPU weights.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

KV_TYPES = [
    ("f16",         16.000),
    ("q8_0",         8.500),
    ("f8_e4m3",      8.000),
    ("q5_1",         6.000),
    ("q5_0",         5.500),
    ("q4_0",         4.500),
    ("manifold_2b",  2.125),
]


def _git_sha(repo: str) -> str:
    if not repo:
        return "unknown"
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def parse_output(text: str) -> dict:
    out: dict = {}
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", text)
    if m_ppl:
        out["ppl"] = float(m_ppl.group(1))
        out["ppl_stderr"] = float(m_ppl.group(2))
    m_ppl_q = re.search(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)", text)
    if m_ppl_q:
        out["ppl"] = float(m_ppl_q.group(1))
        out["ppl_stderr"] = float(m_ppl_q.group(2))
    m_dppl = re.search(r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)", text)
    if m_dppl:
        out["paired_delta_ppl"] = float(m_dppl.group(1))
        out["paired_delta_ppl_stderr"] = float(m_dppl.group(2))
    m_kld = re.search(r"Mean\s+KLD:\s*([0-9.eE+-]+)\s*±\s*([0-9.eE+-]+)", text)
    if m_kld:
        out["mean_kld"] = float(m_kld.group(1))
        out["mean_kld_stderr"] = float(m_kld.group(2))
    m_med = re.search(r"Median\s+KLD:\s*([0-9.eE+-]+)", text)
    if m_med:
        out["median_kld"] = float(m_med.group(1))
    m_max = re.search(r"Maximum\s+KLD:\s*([0-9.eE+-]+)", text)
    if m_max:
        out["max_kld"] = float(m_max.group(1))
    m_same = re.search(r"Same top p:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*%", text)
    if m_same:
        out["same_top1_pct"] = float(m_same.group(1))
    return out


def run_one(
    bin_path: str,
    corpus: str,
    model: str,
    kv_type: str,
    ctx: int,
    chunks: int,
    logits_file: str,
    is_base: bool,
    device: str = "",
) -> dict:
    cmd = [
        bin_path,
        "-m", model,
        "-f", corpus,
    ]
    if device:
        cmd.extend(["-dev", device])
    cmd.extend([
        "-ngl", "99",
        "-nkvo",
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-c", str(ctx),
        "--chunks", str(chunks),
    ])
    if is_base:
        cmd.extend(["--save-all-logits", logits_file])
    else:
        cmd.extend(["--kl-divergence", "--kl-divergence-base", logits_file])

    print(f"\n>>> Running {kv_type} ({'BASE' if is_base else 'KLD'}) ...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        print(proc.stdout[-1500:], flush=True)
        raise RuntimeError(f"llama-perplexity failed for {kv_type} (rc={proc.returncode})")
    parsed = parse_output(proc.stdout)
    parsed["elapsed_s"] = elapsed
    print(f"    {kv_type:12s} | {parsed}", flush=True)
    return parsed


def main() -> None:
    data_dir = os.environ.get("MANIFOLD_DATA_DIR", "")
    default_corpus = str(Path(data_dir) / "wiki.test.raw") if data_dir else ""
    default_repo = os.environ.get("MANIFOLD_LLAMACPP_REPO", "")
    default_bin = (
        str(Path(default_repo) / "build" / "bin" / "llama-perplexity")
        if default_repo
        else (shutil.which("llama-perplexity") or "")
    )
    ap = argparse.ArgumentParser(description="Matched-backend WikiText-2 PPL + KLD study in llama.cpp.")
    ap.add_argument("--model", required=True, help="Path to local GGUF model file.")
    ap.add_argument(
        "--corpus",
        default=os.environ.get("MANIFOLD_WIKI_PATH", default_corpus),
        help="Path to raw evaluation corpus (e.g. wiki.test.raw), or set MANIFOLD_WIKI_PATH / MANIFOLD_DATA_DIR.",
    )
    ap.add_argument(
        "--llama-repo",
        default=default_repo,
        help="Optional path to llama.cpp checkout (PR #34119) for git SHA & binary lookup.",
    )
    ap.add_argument(
        "--bin",
        default=default_bin,
        help="Path to llama-perplexity binary (defaults to $MANIFOLD_LLAMACPP_REPO/build/bin/llama-perplexity or PATH).",
    )
    ap.add_argument("--device", default="", help="Optional llama.cpp -dev backend (e.g. Vulkan0, CUDA0). Empty = default.")
    ap.add_argument("--tag", default="qwen38_27b_q4km")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "llamacpp_kld_matched_v2.json"))
    args = ap.parse_args()

    if not args.bin or not Path(args.bin).is_file():
        raise FileNotFoundError(
            f"llama-perplexity binary not found ({args.bin!r}). "
            "Pass --bin /path/to/llama-perplexity or set MANIFOLD_LLAMACPP_REPO."
        )
    if not args.corpus or not Path(args.corpus).is_file():
        raise FileNotFoundError(
            f"Evaluation corpus not found ({args.corpus!r}). "
            "Pass --corpus /path/to/wiki.test.raw or set MANIFOLD_WIKI_PATH / MANIFOLD_DATA_DIR."
        )
    if not Path(args.model).is_file():
        raise FileNotFoundError(f"GGUF model file not found: {args.model}")

    logits_file = os.path.join(tempfile.gettempdir(), f"kld_base_{args.tag}.bin")
    if os.path.exists(logits_file):
        os.remove(logits_file)

    sha = _git_sha(args.llama_repo)
    results = {}
    try:
        for kv_type, bpw in KV_TYPES:
            is_base = (kv_type == "f16")
            r = run_one(
                args.bin, args.corpus, args.model, kv_type,
                args.ctx, args.chunks, logits_file, is_base=is_base, device=args.device,
            )
            r["bpw"] = bpw
            r["ratio_vs_f16"] = round(16.0 / bpw, 2)
            results[kv_type] = r
    finally:
        if os.path.exists(logits_file):
            os.remove(logits_file)

    out_path = Path(args.out)
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    existing[args.tag] = {
        "git_sha": sha,
        "model": args.model,
        "corpus": args.corpus,
        "backend": f"device={args.device or 'auto'} weights (-ngl 99) + matched CPU FlashAttention KV (-nkvo -fa on on ALL types); note: no unbiased V rescaling in llama.cpp",
        "ctx": args.ctx,
        "chunks": args.chunks,
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
