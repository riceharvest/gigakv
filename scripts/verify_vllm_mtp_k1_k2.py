#!/usr/bin/env python3
"""Verify K1/K2 spec-decode fix: greedy MTP (k=4) vs non-spec (FULL & PIECEWISE) with acceptance metrics."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def _configure_vllm_device(device: str) -> str:
    import torch
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        else:
            device = "cpu"
    if device == "xpu":
        os.environ.setdefault("VLLM_TARGET_DEVICE", "xpu")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        os.environ.setdefault("VLLM_XPU_ENABLE_XPU_GRAPH", "1")
    elif device == "cuda":
        os.environ.setdefault("VLLM_TARGET_DEVICE", "cuda")
    return device


def _git_sha(repo: str) -> str:
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()


def _read_spec_metrics(llm) -> dict:
    out: dict = {}
    try:
        for m in llm.get_metrics():
            if "spec_decode" in m.name:
                out[m.name] = getattr(m, "value", None)
    except Exception as e:
        out["metrics_error"] = str(e)
    return out


def run_mode(model: str, kv_dtype: str, mode: str, prompt: str, max_tokens: int) -> dict:
    from vllm import LLM, SamplingParams
    import vllm

    repo = str(Path(vllm.__file__).resolve().parents[1])
    kwargs = dict(
        model=model,
        kv_cache_dtype=kv_dtype,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        trust_remote_code=True,
        max_num_seqs=2,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    if mode == "mtp":
        kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": 4}
    elif mode == "nospec_piecewise":
        kwargs["compilation_config"] = {"cudagraph_mode": "PIECEWISE"}

    llm = LLM(**kwargs)
    # Warmup on a ~1K-token prompt so all split-K Triton variants are compiled before timing
    _ = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)

    t0 = time.perf_counter()
    outs = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True), use_tqdm=False)
    dt = time.perf_counter() - t0
    o = outs[0].outputs[0]
    metrics = _read_spec_metrics(llm) if mode == "mtp" else {}
    drafts = metrics.get("vllm:spec_decode_num_drafts") or 0
    draft_toks = metrics.get("vllm:spec_decode_num_draft_tokens") or 0
    acc_toks = metrics.get("vllm:spec_decode_num_accepted_tokens") or 0
    res = {
        "git_sha": _git_sha(repo),
        "vllm_file": vllm.__file__,
        "mode": mode,
        "kv_cache_dtype": kv_dtype,
        "n_tokens": len(o.token_ids),
        "elapsed_s": round(dt, 3),
        "tok_s": round(len(o.token_ids) / dt, 2),
        "spec_metrics": metrics,
        "acceptance_rate": round(acc_toks / draft_toks, 4) if draft_toks else None,
        "mean_accepted_len": round(1.0 + (acc_toks / drafts), 3) if drafts else None,
        "token_ids": list(o.token_ids),
        "text_prefix": o.text[:200],
    }
    del llm
    return res


def main() -> None:
    data_dir = os.environ.get("MANIFOLD_DATA_DIR", "")
    default_wiki = os.environ.get("MANIFOLD_WIKI_PATH", str(Path(data_dir) / "wiki.test.raw") if data_dir else "")
    ap = argparse.ArgumentParser(description="Verify greedy MTP spec-decode parity vs non-spec FULL/PIECEWISE in vLLM.")
    ap.add_argument("--model", default=os.environ.get("MANIFOLD_MODEL", "Qwen/Qwen3-4B-Instruct-2507"))
    ap.add_argument("--kv-cache-dtype", default="manifold_5b5b_fp16")
    ap.add_argument("--wiki", default=default_wiki, help="Path to WikiText-2 test corpus (wiki.test.raw), or set MANIFOLD_WIKI_PATH / MANIFOLD_DATA_DIR.")
    ap.add_argument("--vllm-repo", default=os.environ.get("MANIFOLD_VLLM_REPO", ""), help="Optional path to vLLM repo checkout to prepend to PYTHONPATH.")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "xpu", "cpu"))
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "vllm_mtp_k1_k2_verify_b70.json"))
    ap.add_argument("--worker", default=None, help="Internal: run single mode (nospec_full/nospec_piecewise/mtp).")
    args = ap.parse_args()

    resolved_dev = _configure_vllm_device(args.device)
    if args.worker is not None:
        if not args.wiki or not Path(args.wiki).is_file():
            raise FileNotFoundError(
                f"WikiText-2 corpus not found ({args.wiki!r}). "
                "Pass --wiki /path/to/wiki.test.raw or set MANIFOLD_WIKI_PATH / MANIFOLD_DATA_DIR."
            )
        wiki = Path(args.wiki).read_text()
        prompt = wiki[500:4500]
        res = run_mode(args.model, args.kv_cache_dtype, args.worker, prompt, args.max_tokens)
        print("__MTP_RES__" + json.dumps(res), flush=True)
        return

    if not args.wiki or not Path(args.wiki).is_file():
        raise FileNotFoundError(
            f"WikiText-2 corpus not found ({args.wiki!r}). "
            "Pass --wiki /path/to/wiki.test.raw or set MANIFOLD_WIKI_PATH / MANIFOLD_DATA_DIR."
        )

    env = os.environ.copy()
    if args.vllm_repo:
        env["PYTHONPATH"] = args.vllm_repo
    results = {}
    for mode in ("nospec_full", "nospec_piecewise", "mtp"):
        out = subprocess.check_output(
            [
                sys.executable, "-u", __file__,
                "--worker", mode,
                "--device", resolved_dev,
                "--model", args.model,
                "--kv-cache-dtype", args.kv_cache_dtype,
                "--wiki", args.wiki,
                "--max-tokens", str(args.max_tokens),
            ],
            text=True, env=env, stderr=subprocess.STDOUT,
        )
        for line in out.splitlines():
            if line.startswith("__MTP_RES__"):
                results[mode] = json.loads(line[len("__MTP_RES__"):])

    a = results["nospec_full"]["token_ids"]
    b = results["nospec_piecewise"]["token_ids"]
    c = results["mtp"]["token_ids"]
    summary = {
        "git_sha": results["mtp"]["git_sha"],
        "exact_match_mtp_vs_full": a == c,
        "exact_match_mtp_vs_piecewise": b == c,
        "exact_match_full_vs_piecewise": a == b,
        "n_tokens": len(a),
        "nospec_full_tok_s": results["nospec_full"]["tok_s"],
        "nospec_piecewise_tok_s": results["nospec_piecewise"]["tok_s"],
        "mtp_tok_s": results["mtp"]["tok_s"],
        "mtp_acceptance_rate": results["mtp"]["acceptance_rate"],
        "mtp_mean_accepted_len": results["mtp"]["mean_accepted_len"],
        "runs": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
