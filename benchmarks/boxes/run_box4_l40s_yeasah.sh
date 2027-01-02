#!/usr/bin/env bash
# Box 4 — Ada 1x L40S 48GB (sm_89, CloudRift $0.65/hr) Qwen3-14B Perf + Yeasah v0.36.0 Checks
# Target: CloudRift `l40s-24c-kn.1` ($0.65/hr, 11 vCPU, 226 GiB RAM, 297 GiB NVMe)
# Target runtime: ~58 min (0.97 hr) | Est. CloudRift cost: ~$0.63
#
# Runs natively on CloudRift bare Ubuntu VMs (`riftuser`, managed uv Python 3.12 with Python.h)
# OR inside a prebuilt `vllm/vllm-openai:v0.36.0` (x86_64/arm64) container. Zero Vast.ai assumptions.
#
# Usage:
#   bash benchmarks/boxes/run_box4_l40s_yeasah.sh [OUT_DIR]

set -euo pipefail

WORK_ROOT="${WORK_ROOT:-${HOME}/gigakv_work}"
OUT_DIR="${1:-${WORK_ROOT}/results/box4_l40s}"
MODEL_KEY="qwen3_14b"
MODEL_HF="${BOX4_MODEL_HF:-Qwen/Qwen3-14B}"
GEMMA4_HF="${GEMMA4_HF:-google/gemma-4-12B-it}"
QWEN35_2B_HF="${QWEN35_2B_HF:-Qwen/Qwen3.5-2B}"
DFLASH_DRAFT_HF="${DFLASH_DRAFT_HF:-}"
GPU_MEM="${BOX4_GPU_MEM:-0.90}"
MAX_LEN="${BOX4_MAX_LEN:-32768}"
PORT="${BOX4_PORT:-8199}"
TRIALS_INF="${BOX4_TRIALS_INF:-3}"
NP_8K_UNSAT="${BOX4_NP_8K_UNSAT:-64}"
NP_8K_INF="${BOX4_NP_8K_INF:-100}"
GIGAKV_VER="${GIGAKV_VER:-0.5.6}"
VLLM_VER="${VLLM_VER:-0.36.0}"
OVERWRITE="${OVERWRITE:-0}"

export PATH="${HOME}/.local/bin:${PATH}"
export HF_HOME="${HF_HOME:-${WORK_ROOT}/hf_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${WORK_ROOT}/triton_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUT_DIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}"

BG_PIDS=()
ACTIVE_SERVER_PID=""
cleanup() {
  if [[ -n "${ACTIVE_SERVER_PID:-}" ]]; then
    kill "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    wait "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    ACTIVE_SERVER_PID=""
  fi
  for p in "${BG_PIDS[@]:-}"; do
    [[ -n "${p}" ]] || continue
    kill "${p}" 2>/dev/null || true
    wait "${p}" 2>/dev/null || true
  done
}
trap cleanup EXIT

log() {
  printf '[Box4 %s] %s\n' "$(date -u +'%H:%M:%S')" "$*"
}

if [[ "${GEMMA4_HF}" == google/* ]] && [[ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ]] \
   && [[ ! -s "${HF_HOME}/token" ]] && [[ ! -s "${HOME}/.cache/huggingface/token" ]]; then
  log "ERROR: ${GEMMA4_HF} is a gated Hugging Face model. Export HF_TOKEN before launching Box 4."
  exit 1
fi

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
}

setup_managed_venv() {
  local vdir="$1"
  if [[ -x "${vdir}/bin/vllm" ]]; then return; fi
  ensure_uv
  log "Creating managed Python 3.12 venv ${vdir} (vllm==${VLLM_VER}, gigakv==${GIGAKV_VER})..."
  uv venv --python-preference only-managed --python 3.12 "${vdir}"
  "${vdir}/bin/python" -c "import os, sysconfig; inc=sysconfig.get_path('include'); assert os.path.isfile(os.path.join(inc, 'Python.h')), f'Missing Python.h in {inc}'"
  uv pip install --python "${vdir}/bin/python" "vllm==${VLLM_VER}" hf_transfer ninja datasets lm-eval
  uv pip install --python "${vdir}/bin/python" --no-deps "gigakv==${GIGAKV_VER}"
}

gigakv_env_args() {
  local arm="$1"
  if [[ "${arm}" == giga_* || "${arm}" == manifold_* ]]; then
    echo "GIGAKV_PROFILE=enterprise VLLM_MANIFOLD_AUTO_DEMOTE=0 GIGAKV_AUTO_ABSORB_RV=1 GIGAKV_5B_FP8_MMA=0"
  else
    echo "-u GIGAKV_PROFILE -u MANIFOLD_KV_PROFILE -u GIGAKV_DTYPE -u MANIFOLD_KV -u GIGA_KV -u GIGAKV_AUTO_ABSORB_RV"
  fi
}

# ---------------------------------------------------------------------------
# Phase 0: CloudRift bare-Ubuntu managed venv bootstrap + prefetch Qwen3-14B & Yeasah models
# ---------------------------------------------------------------------------
VENV_DIR="${WORK_ROOT}/venv_v36"
if command -v vllm >/dev/null 2>&1 && python3 -c "import vllm; assert vllm.__version__.startswith('${VLLM_VER}')" 2>/dev/null; then
  PY_BIN="$(command -v python3)"
  VLLM_BIN="$(command -v vllm)"
  pip install -q --no-deps "gigakv==${GIGAKV_VER}"
  pip install -q hf_transfer lm-eval datasets
  LM_EVAL_BIN="$(command -v lm_eval)"
else
  setup_managed_venv "${VENV_DIR}"
  PY_BIN="${VENV_DIR}/bin/python"
  VLLM_BIN="${VENV_DIR}/bin/vllm"
  LM_EVAL_BIN="${VENV_DIR}/bin/lm_eval"
fi

log "Prefetching ${MODEL_HF} (29.5 GB)..."
"${PY_BIN}" - "${MODEL_HF}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], ignore_patterns=["*.pt", "*.bin"])
PY

log "Launching background prefetch for Yeasah models (${GEMMA4_HF}, ${QWEN35_2B_HF})..."
(
  "${PY_BIN}" - "${GEMMA4_HF}" "${QWEN35_2B_HF}" "${DFLASH_DRAFT_HF}" <<'PY'
import sys
from huggingface_hub import snapshot_download
for m in sys.argv[1:]:
    if not m:
        continue
    try:
        snapshot_download(m, ignore_patterns=["*.pt", "*.bin"])
        print("Prefetched:", m, flush=True)
    except Exception as exc:
        print(f"WARN prefetch {m}: {exc}", flush=True)
PY
) > "${OUT_DIR}/bg_prefetch.log" 2>&1 &
PREFETCH_PID=$!
BG_PIDS+=("${PREFETCH_PID}")

# ---------------------------------------------------------------------------
# Phase 1: Qwen3-14B BF16 4-arm Serving Perf (vLLM 0.36.0, 1 server boot/arm) + Latency
# ---------------------------------------------------------------------------
for arm in auto fp8 giga_5b5b giga_4b4b; do
  arm_dir="${OUT_DIR}/vllm-latest/${MODEL_KEY}/${arm}"
  mkdir -p "${arm_dir}"
  out_1k="${arm_dir}/serve_1024_512.json"
  out_8k="${arm_dir}/serve_8192_512.json"
  env_str="$(gigakv_env_args "${arm}")"

  if [[ ! -f "${out_1k}" || ! -f "${out_8k}" || "${OVERWRITE}" == "1" ]]; then
    srv_log="${arm_dir}/server.log"
    log "[CloudRift L40S v0.36.0 | ${arm}] Booting ${MODEL_HF} ONCE for 1024/512 + 8192/512..."
    # shellcheck disable=SC2086
    env ${env_str} "${VLLM_BIN}" serve "${MODEL_HF}" \
      --tensor-parallel-size 1 \
      --kv-cache-dtype "${arm}" \
      --gpu-memory-utilization "${GPU_MEM}" \
      --max-model-len "${MAX_LEN}" \
      --no-enable-prefix-caching \
      --port "${PORT}" > "${srv_log}" 2>&1 &
    spid=$!
    ACTIVE_SERVER_PID="${spid}"

    ready=0
    for _ in $(seq 1 300); do
      if ! kill -0 "${spid}" 2>/dev/null; then break; fi
      if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
      sleep 2
    done
    if [[ "${ready}" != "1" ]]; then
      log "ERROR: server failed for ${arm}. Tail:"
      tail -n 40 "${srv_log}" >&2
      kill "${spid}" 2>/dev/null || true
      exit 1
    fi

    "${PY_BIN}" - "${srv_log}" "${arm_dir}/capacity.json" <<'PY'
import json, re, sys
from pathlib import Path
txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
blocks = re.search(r"#\s*GPU blocks:\s*([\d,]+)", txt) or re.search(r"GPU blocks:\s*([\d,]+)", txt)
toks = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
conc = re.search(r"Maximum concurrency[^:]*:\s*([\d.]+)x", txt)
cg = bool(re.search(r"Capturing CUDA graphs|Graph capturing finished", txt, re.I))
be = re.search(r"Using\s+([A-Za-z0-9_]+)\s+(?:attention\s+)?backend", txt, re.I)
cap = {
    "gpu_blocks": int(blocks.group(1).replace(",", "")) if blocks else None,
    "kv_capacity_tokens": int(toks.group(1).replace(",", "")) if toks else None,
    "max_concurrency": float(conc.group(1)) if conc else None,
    "cuda_graphs_captured": cg,
    "attn_backend": be.group(1) if be else "unknown",
}
Path(sys.argv[2]).write_text(json.dumps(cap, indent=2) + "\n")
print("Capacity:", cap)
PY

    for cfg_pair in "1024:512:200:300:2,8,inf:${out_1k}" "8192:512:${NP_8K_UNSAT}:${NP_8K_INF}:4,inf:${out_8k}"; do
      IFS=':' read -r il ol np_u np_i rcsv ojson <<< "${cfg_pair}"
      if [[ -f "${ojson}" && "${OVERWRITE}" != "1" ]]; then continue; fi
      rdir="${arm_dir}/raw_serve_${il}_${ol}"
      mkdir -p "${rdir}"
      IFS=',' read -r -a r_arr <<< "${rcsv}"
      r_idx=0
      for r in "${r_arr[@]}"; do
        r_idx=$((r_idx + 1))
        nt=1; np="${np_u}"
        if [[ "${r}" == "inf" ]]; then nt="${TRIALS_INF}"; np="${np_i}"; fi
        for t in $(seq 1 "${nt}"); do
          rf="${rdir}/rate_${r}_t${t}.json"
          trial_seed=$((il * 100 + r_idx * 10 + t))
          if [[ ! -f "${rf}" || "${OVERWRITE}" == "1" ]]; then
            "${VLLM_BIN}" bench serve --backend vllm --model "${MODEL_HF}" --port "${PORT}" \
              --dataset-name random --random-input-len "${il}" --random-output-len "${ol}" \
              --num-prompts "${np}" --num-warmups 5 --request-rate "${r}" \
              --seed "${trial_seed}" --ignore-eos --temperature 0.0 \
              --save-result --result-dir "${rdir}" --result-filename "$(basename "${rf}")"
          fi
        done
      done
      "${PY_BIN}" - "${rdir}" "${ojson}" "${rcsv}" "${TRIALS_INF}" <<'PY'
import json, sys
from pathlib import Path
rd, out_p, rcsv, tinf = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
out = {"rates": {}}
for r in rcsv.split(","):
    n = tinf if r == "inf" else 1
    trials = [{"trial": t, "metrics": json.loads((rd / f"rate_{r}_t{t}.json").read_text())} for t in range(1, n + 1) if (rd / f"rate_{r}_t{t}.json").is_file()]
    if n > 1:
        out["rates"][r] = {"trials": trials}
    elif trials:
        out["rates"][r] = {"metrics": trials[0]["metrics"]}
tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(out, indent=2) + "\n")
tmp.replace(out_p)
PY
    done

    kill "${spid}" 2>/dev/null || true
    wait "${spid}" 2>/dev/null || true
    ACTIVE_SERVER_PID=""
  fi

  lat_json="${arm_dir}/latency.json"
  if [[ ! -f "${lat_json}" || "${OVERWRITE}" == "1" ]]; then
    mkdir -p "${arm_dir}/raw_latency"
    for bs in 1 8 32 64; do
      bf="${arm_dir}/raw_latency/b${bs}.json"
      if [[ ! -f "${bf}" || "${OVERWRITE}" == "1" ]]; then
        # shellcheck disable=SC2086
        env ${env_str} "${VLLM_BIN}" bench latency \
          --model "${MODEL_HF}" --tensor-parallel-size 1 \
          --kv-cache-dtype "${arm}" --gpu-memory-utilization "${GPU_MEM}" \
          --max-model-len "${MAX_LEN}" \
          --input-len 1024 --output-len 256 --batch-size "${bs}" \
          --num-iters-warmup 5 --num-iters 10 --output-json "${bf}"
      fi
    done
    "${PY_BIN}" - "${arm_dir}/raw_latency" "${lat_json}" <<'PY'
import json, sys
from pathlib import Path
rd, out_p = Path(sys.argv[1]), Path(sys.argv[2])
res = {bs: {"metrics": json.loads((rd / f"b{bs}.json").read_text())} for bs in ("1", "8", "32", "64") if (rd / f"b{bs}.json").is_file()}
tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(res, indent=2) + "\n")
tmp.replace(out_p)
PY
  fi
done

log "Waiting for background Yeasah model prefetch..."
wait "${PREFETCH_PID}" || true

# ---------------------------------------------------------------------------
# Phase 2: Yeasah Live v0.36.0 Enterprise Regression Gate (~12m)
# ---------------------------------------------------------------------------
YEASAH_JSON="${OUT_DIR}/yeasah_box4_checks.json"
log "Running Yeasah live v0.36.0 regression checks -> ${YEASAH_JSON}"
"${PY_BIN}" - "${YEASAH_JSON}" "${MODEL_HF}" "${GEMMA4_HF}" "${QWEN35_2B_HF}" "${DFLASH_DRAFT_HF}" "${PORT}" "${VLLM_BIN}" "${LM_EVAL_BIN}" <<'PY'
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

out_p, q14_hf, gemma_hf, q35_hf, dflash_hf, port, vllm_bin, lm_eval_bin = (
    Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7], sys.argv[8]
)
report = {"vllm_version": "0.36.0", "checks": {}}

def _probe_serve(tag: str, model_id: str, dtype: str, extra_args=None, extra_env=None, prompt="Explain TCP congestion control in 2 sentences.", use_chat=False):
    env = dict(os.environ)
    env.update({"GIGAKV_PROFILE": "enterprise", "VLLM_MANIFOLD_AUTO_DEMOTE": "0", "GIGAKV_AUTO_ABSORB_RV": "1", "GIGAKV_5B_FP8_MMA": "0"})
    if extra_env:
        env.update(extra_env)
    log_p = out_p.parent / f"yeasah_{tag}.log"
    cmd = [vllm_bin, "serve", model_id, "--kv-cache-dtype", dtype, "--gpu-memory-utilization", "0.85", "--max-model-len", "16384", "--port", str(port)]
    if extra_args:
        cmd.extend(extra_args)
    with open(log_p, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    ready, text, metrics_txt = False, "", ""
    for _ in range(180):
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(2)
    if ready:
        if use_chat:
            body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64, "temperature": 0.0}).encode()
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
        else:
            body = json.dumps({"model": model_id, "prompt": prompt, "max_tokens": 64, "temperature": 0.0}).encode()
            url = f"http://127.0.0.1:{port}/v1/completions"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
            text = resp["choices"][0]["message"]["content"] if use_chat else resp["choices"][0]["text"]
        except Exception as exc:
            text = f"ERR: {exc}"
        try:
            metrics_txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode()
        except Exception:
            pass
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
    txt = log_p.read_text(errors="replace")
    blocks = re.search(r"#\s*GPU blocks:\s*([\d,]+)", txt) or re.search(r"GPU blocks:\s*([\d,]+)", txt)
    toks = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
    return {
        "ready": ready,
        "gpu_blocks": int(blocks.group(1).replace(",", "")) if blocks else None,
        "kv_capacity_tokens": int(toks.group(1).replace(",", "")) if toks else None,
        "cuda_graphs": bool(re.search(r"Capturing CUDA graphs|Graph capturing finished", txt, re.I)),
        "sample_output": text[:160],
        "metrics_excerpt": "\n".join(l for l in metrics_txt.splitlines() if "spec_decode" in l)[:400],
    }

report["checks"]["compat_manifold_5b5b_fp16"] = _probe_serve("shim_5b5b", q35_hf, "manifold_5b5b_fp16")
report["checks"]["compat_manifold_4b4b"] = _probe_serve("shim_4b4b", q35_hf, "manifold_4b4b")
report["checks"]["gemma4_mp_giga_4b4b"] = _probe_serve(
    "gemma4_mp",
    gemma_hf,
    "giga_4b4b",
    extra_args=["--limit-mm-per-prompt", '{"image":0,"audio":0,"video":0}'],
    extra_env={"VLLM_ENABLE_V1_MULTIPROCESSING": "1"},
    use_chat=True,
)

long_prompt = ("The quick brown fox jumps over the lazy dog. " * 900) + "\nSummarize the sentence above in 5 words:"
if dflash_hf:
    spec_cfg = json.dumps({"model": dflash_hf, "method": "dflash", "num_speculative_tokens": 4, "kv_cache_dtype": "auto"})
    report["checks"]["qwen35_dflash_fp8"] = _probe_serve("dflash_fp8", q35_hf, "fp8", ["--speculative-config", spec_cfg], prompt=long_prompt)
    report["checks"]["qwen35_dflash_giga_4b4b"] = _probe_serve("dflash_4b4b", q35_hf, "giga_4b4b", ["--speculative-config", spec_cfg], prompt=long_prompt)
else:
    report["checks"]["qwen35_dflash"] = {"skipped": "Set DFLASH_DRAFT_HF env var to run DFlash drafter check"}

gsm_res = {}
for arm in ("auto", "fp8", "giga_5b5b", "giga_4b4b"):
    gdir = out_p.parent / "gsm8k" / arm
    gdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if arm.startswith("giga_"):
        env.update({"GIGAKV_PROFILE": "enterprise", "VLLM_MANIFOLD_AUTO_DEMOTE": "0", "GIGAKV_AUTO_ABSORB_RV": "1", "GIGAKV_5B_FP8_MMA": "0"})
    else:
        for _k in ("GIGAKV_PROFILE", "MANIFOLD_KV_PROFILE", "GIGAKV_DTYPE", "MANIFOLD_KV", "GIGA_KV", "GIGAKV_AUTO_ABSORB_RV"):
            env.pop(_k, None)
    cmd = [
        lm_eval_bin, "--model", "vllm",
        "--model_args", f"pretrained={q14_hf},tensor_parallel_size=1,kv_cache_dtype={arm},gpu_memory_utilization=0.88,max_model_len=8192",
        "--tasks", "gsm8k", "--num_fewshot", "5", "--batch_size", "auto",
        "--output_path", str(gdir),
    ]
    rc = subprocess.run(cmd, env=env).returncode
    cands = sorted(gdir.rglob("results_*.json"))
    if rc == 0 and cands:
        gsm_res[arm] = json.loads(cands[-1].read_text()).get("results", {}).get("gsm8k", {})
    else:
        gsm_res[arm] = {"rc": rc}
report["checks"]["gsm8k_qwen3_14b"] = gsm_res

tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(report, indent=2) + "\n")
tmp.replace(out_p)
print(json.dumps(report, indent=2))
PY

log "Box 4 (CloudRift 1x L40S Qwen3-14B + Yeasah checks) complete! Saved under ${OUT_DIR}. TERMINATE VIA rift IMMEDIATELY!"
