#!/usr/bin/env bash
# Box 3 — Blackwell 1x RTX PRO 6000 96GB (sm_120) Accuracy + Yeasah Qwen3.8-27B MTP Check
# Target: CloudRift `rtxpro6000-7-72-750-xam.1` ($1.99/hr, 7 vCPU, 72 GiB RAM, 794 GiB NVMe)
# Target runtime: ~127-135 min (~2.2 hr) | Est. CloudRift cost: ~$4.38
#
# Runs natively on CloudRift bare Ubuntu VMs (`riftuser`, managed uv Python 3.12 with Python.h)
# OR inside a prebuilt vLLM container. Zero Vast.ai assumptions.
#
# Solves BOTH hidden traps in one 96 GB native-FP8 box:
#   1) 256K BF16 openai/mrcr (80.81 GiB) fits cleanly inside 95.5 GiB (no 80 GB OOM)
#   2) Native FP8-MMA giga_4b4b Thinking (KL vs sm_90 = 1.6e-9, no sm_80 A100 mismatch)
# Plus:
#   3) 10-doc cross-arch 8K KLD on sm_120
#   4) 10m Yeasah Qwen3.8-27B MTP 3rd-position acceptance check on vLLM 0.36.0
#
# Usage:
#   bash benchmarks/boxes/run_box3_pro6000_acc.sh [OUT_DIR]

set -euo pipefail
shopt -s globstar nullglob

WORK_ROOT="${WORK_ROOT:-${HOME}/gigakv_work}"
OUT_DIR="${1:-${WORK_ROOT}/results/box3_pro6000_acc}"
INSTRUCT_HF="${BOX3_INSTRUCT_HF:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
THINKING_HF="${BOX3_THINKING_HF:-Qwen/Qwen3-30B-A3B-Thinking-2507}"
QWEN38_MTP_HF="${QWEN38_MTP_HF:-Qwen/Qwen3.8-27B}"
THINKING_ARMS="${THINKING_ARMS:-giga_4b4b}"
MRCR_ARMS="${MRCR_ARMS:-auto,fp8,turboquant_4bit_nc,giga_5b5b,giga_4b4b}"
GPU_MEM="${BOX3_GPU_MEM:-0.94}"
PORT="${BOX3_PORT:-8199}"
GIGAKV_VER="${GIGAKV_VER:-0.5.6}"
VLLM_RH_VER="${VLLM_RH_VER:-0.20.2}"
VLLM_LATEST_VER="${VLLM_LATEST_VER:-0.36.0}"
OVERWRITE="${OVERWRITE:-0}"

export PATH="${HOME}/.local/bin:${PATH}"
export HF_HOME="${HF_HOME:-${WORK_ROOT}/hf_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${WORK_ROOT}/triton_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUT_DIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}"

BG_PIDS=()
cleanup() {
  for p in "${BG_PIDS[@]:-}"; do
    kill "${p}" 2>/dev/null || true
    wait "${p}" 2>/dev/null || true
  done
}
trap cleanup EXIT

log() {
  printf '[Box3 %s] %s\n' "$(date -u +'%H:%M:%S')" "$*"
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
}

setup_managed_venv() {
  local vdir="$1" vllm_ver="$2" extra_pkgs="$3"
  if [[ -x "${vdir}/bin/vllm" ]]; then return; fi
  ensure_uv
  log "Creating managed Python 3.12 venv ${vdir} (vllm==${vllm_ver}, gigakv==${GIGAKV_VER})..."
  uv venv --python-preference only-managed --python 3.12 "${vdir}"
  "${vdir}/bin/python" -c "import os, sysconfig; inc=sysconfig.get_path('include'); assert os.path.isfile(os.path.join(inc, 'Python.h')), f'Missing Python.h in {inc}'"
  # shellcheck disable=SC2086
  uv pip install --python "${vdir}/bin/python" "vllm==${vllm_ver}" hf_transfer ninja ${extra_pkgs}
  uv pip install --python "${vdir}/bin/python" --no-deps "gigakv==${GIGAKV_VER}"
}

# ---------------------------------------------------------------------------
# Phase 0: CloudRift bare-Ubuntu managed venvs + parallel background prefetch
# ---------------------------------------------------------------------------
VENV_RH="${WORK_ROOT}/venv_v20"
VENV_LAT="${WORK_ROOT}/venv_v36"

if command -v vllm >/dev/null 2>&1 && python3 -c "import vllm; assert vllm.__version__.startswith('${VLLM_RH_VER}')" 2>/dev/null; then
  PY_RH="$(command -v python3)"
  LM_EVAL_RH="$(command -v lm_eval || echo "${VENV_RH}/bin/lm_eval")"
  pip install -q --no-deps "gigakv==${GIGAKV_VER}"
  pip install -q hf_transfer datasets lm-eval
else
  setup_managed_venv "${VENV_RH}" "${VLLM_RH_VER}" "datasets lm-eval"
  PY_RH="${VENV_RH}/bin/python"
  LM_EVAL_RH="${VENV_RH}/bin/lm_eval"
fi

log "Prefetching ${INSTRUCT_HF} (61 GB)..."
"${PY_RH}" - "${INSTRUCT_HF}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], ignore_patterns=["*.pt", "*.bin"])
PY

log "Launching background prefetch for ${THINKING_HF} + ${QWEN38_MTP_HF} + ${VENV_LAT}..."
(
  "${PY_RH}" - "${THINKING_HF}" "${QWEN38_MTP_HF}" <<'PY'
import sys
from huggingface_hub import snapshot_download
for m in sys.argv[1:]:
    try:
        snapshot_download(m, ignore_patterns=["*.pt", "*.bin"])
        print("Prefetched:", m, flush=True)
    except Exception as exc:
        print(f"WARN prefetch {m}: {exc}", flush=True)
PY
  setup_managed_venv "${VENV_LAT}" "${VLLM_LATEST_VER}" ""
) > "${OUT_DIR}/bg_prefetch.log" 2>&1 &
PREFETCH_PID=$!
BG_PIDS+=("${PREFETCH_PID}")

# ---------------------------------------------------------------------------
# Phase 1: ALL 5 arms of openai/mrcr 256K (n=20/bucket = 160 deterministic paired CRN prompts)
# ---------------------------------------------------------------------------
MRCR_MANIFEST="${OUT_DIR}/mrcr_160_ids.json"
MRCR_JSON="${OUT_DIR}/mrcr_256k.json"
MRCR_PY="${OUT_DIR}/_run_mrcr.py"
log "Running openai/mrcr 256K (n=20/bucket = 160 paired CRN prompts) across: ${MRCR_ARMS}"
cat > "${MRCR_PY}" <<'PY'
import gc, json, os, random, sys, time
from difflib import SequenceMatcher
from pathlib import Path
import torch
from datasets import load_dataset
from vllm import LLM, SamplingParams

BUCKETS = [(4096, 8192), (8192, 16384), (16384, 32768), (32768, 65536), (65536, 98304), (98304, 131072), (131072, 196608), (196608, 262144)]

def _grade(pred: str, answer: str, prefix: str) -> float:
    if prefix and not pred.startswith(prefix):
        return 0.0
    p = pred[len(prefix):] if prefix else pred
    a = answer[len(prefix):] if (prefix and answer.startswith(prefix)) else answer
    return float(SequenceMatcher(None, p, a).ratio())

def _format_mrcr_prompt(raw_prompt, tokenizer) -> str:
    """openai/mrcr stores `prompt` as a JSON-serialized chat-message list."""
    msgs = None
    if isinstance(raw_prompt, list):
        msgs = raw_prompt
    elif isinstance(raw_prompt, str) and raw_prompt.lstrip().startswith("["):
        try:
            parsed = json.loads(raw_prompt)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) and "role" in parsed[0]:
                msgs = parsed
        except Exception:
            msgs = None
    if msgs is not None and tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return str(raw_prompt)

def main() -> None:
    model_id, manifest_p, out_p, arms_csv, gpu_mem, overwrite = (
        sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], float(sys.argv[5]), sys.argv[6] == "1"
    )
    ds = load_dataset("openai/mrcr", split="train")
    if manifest_p.is_file():
        sel_indices = json.loads(manifest_p.read_text())
    else:
        rng = random.Random(20260511)
        by_b = {f"{lo}_{hi}": [] for lo, hi in BUCKETS}
        for idx, row in enumerate(ds):
            if int(row.get("n_needles", 2)) != 2:
                continue
            est_toks = len(str(row.get("prompt", ""))) // 4
            for lo, hi in BUCKETS:
                if lo <= est_toks < hi:
                    by_b[f"{lo}_{hi}"].append(idx)
                    break
        sel_indices = {}
        for bname, idxs in by_b.items():
            rng.shuffle(idxs)
            sel_indices[bname] = sorted(idxs[:20])
        manifest_p.write_text(json.dumps(sel_indices, indent=2) + "\n")

    state = json.loads(out_p.read_text()) if (out_p.is_file() and not overwrite) else {"model": model_id, "gpu": "unknown", "arms": {}}

    flat_items = []
    for bname, idxs in sel_indices.items():
        for idx in idxs:
            row = ds[idx]
            flat_items.append((bname, idx, row["prompt"], row["answer"], row.get("random_string_to_prepend", "")))

    for arm in arms_csv.split(","):
        if arm in state["arms"] and not overwrite:
            print(f"[MRCR skip/resume] {arm}", flush=True)
            continue
        t0 = time.time()
        if arm.startswith(("giga_", "manifold_")):
            os.environ["GIGAKV_PROFILE"] = "enterprise"
            os.environ["VLLM_MANIFOLD_AUTO_DEMOTE"] = "0"
            os.environ["GIGAKV_AUTO_ABSORB_RV"] = "1"
            os.environ["GIGAKV_5B_FP8_MMA"] = "0"
        else:
            for _k in (
                "GIGAKV_PROFILE",
                "MANIFOLD_KV_PROFILE",
                "GIGAKV_DTYPE",
                "MANIFOLD_KV",
                "GIGA_KV",
                "GIGAKV_AUTO_ABSORB_RV",
                "VLLM_MANIFOLD_AUTO_DEMOTE",
                "GIGAKV_5B_FP8_MMA",
            ):
                os.environ.pop(_k, None)
        llm = LLM(
            model=model_id,
            tensor_parallel_size=1,
            kv_cache_dtype=arm,
            gpu_memory_utilization=gpu_mem,
            max_model_len=262144,
            enable_prefix_caching=False,
        )
        tok = llm.get_tokenizer()
        formatted_prompts = []
        for x in flat_items:
            p_str = _format_mrcr_prompt(x[2], tok)
            ids = tok.encode(p_str, add_special_tokens=False)
            formatted_prompts.append({"prompt_token_ids": ids[-260096:] if len(ids) > 260096 else ids})
        sp = SamplingParams(temperature=0.0, max_tokens=2048)
        outs = llm.generate(formatted_prompts, sp)
        per_b = {b: [] for b in sel_indices}
        for (bname, idx, _, ans, pref), o in zip(flat_items, outs):
            pred = o.outputs[0].text if o.outputs else ""
            per_b[bname].append({"idx": idx, "score": round(_grade(pred, ans, pref), 6)})
        b_means = {b: round(sum(x["score"] for x in xs) / max(len(xs), 1), 6) for b, xs in per_b.items()}
        auc = round(sum(b_means.values()) / max(len(b_means), 1), 6)
        if state.get("gpu") in (None, "", "unknown"):
            try:
                state["gpu"] = torch.cuda.get_device_name(0)
            except Exception:
                pass
        state["arms"][arm] = {"auc": auc, "bucket_means": b_means, "per_bucket": per_b, "elapsed_s": round(time.time() - t0, 1)}
        tmp = Path(str(out_p) + ".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        tmp.replace(out_p)
        print(f"[MRCR {arm}] AUC={auc:.4f} ({time.time() - t0:.1f}s)", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
PY
"${PY_RH}" "${MRCR_PY}" "${INSTRUCT_HF}" "${MRCR_MANIFEST}" "${MRCR_JSON}" "${MRCR_ARMS}" "${GPU_MEM}" "${OVERWRITE}"

# ---------------------------------------------------------------------------
# Phase 2: Cross-arch 10-doc shared-prefix 8K KLD on sm_120
# ---------------------------------------------------------------------------
KLD_JSON="${OUT_DIR}/kld_8k_sm120.json"
if [[ ! -f "${KLD_JSON}" || "${OVERWRITE}" == "1" ]]; then
  log "Running 10-doc sm_120 cross-arch 8K KLD on ${INSTRUCT_HF}..."
  "${PY_RH}" - "${INSTRUCT_HF}" "${KLD_JSON}" <<'PY'
import json, sys
from pathlib import Path
import torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from gigakv.codec import encode as giga_encode, decode as giga_decode
from gigakv.layout import PRESETS

model_id, out_p = sys.argv[1], Path(sys.argv[2])
tok = AutoTokenizer.from_pretrained(model_id)
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
ids = tok("\n\n".join(r["text"] for r in ds if len(r["text"]) > 200), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
docs = [ids[i * 8192 : (i + 1) * 8192] for i in range(min(10, len(ids) // 8192))]
mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto").eval()

def _fp8(x):
    fp8_dt = (
        torch.float8_e4m3fnuz
        if (getattr(torch.version, "hip", None) is not None and "gfx94" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") and hasattr(torch, "float8_e4m3fnuz"))
        else torch.float8_e4m3fn
    )
    fp8_max = float(torch.finfo(fp8_dt).max)
    sc = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / fp8_max
    return ((x / sc).clamp(-fp8_max, fp8_max).to(fp8_dt).float() * sc.float()).to(x.dtype)

def _extract(pkv, n):
    if hasattr(pkv, "layers"):
        return [(ly.keys[:, :, :n].clone(), ly.values[:, :, :n].clone()) for ly in pkv.layers]
    return [(pkv.key_cache[i][:, :, :n].clone(), pkv.value_cache[i][:, :, :n].clone()) for i in range(len(pkv))]

def _cache(pairs):
    c = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        c.update(k.clone(), v.clone(), i)
    return c

def _giga(k, v, name):
    cfg = PRESETS[name]
    kt, vt = k[0].transpose(0, 1).contiguous(), v[0].transpose(0, 1).contiguous()
    T_full = (kt.shape[0] // cfg.sub_block) * cfg.sub_block
    sm = torch.arange(T_full, device=kt.device) < 4
    kq, vq = giga_decode(giga_encode(kt[:T_full], vt[:T_full], cfg, sink_mask=sm), cfg, out_dtype=k.dtype)
    return kq.to(kt.device).transpose(0, 1).unsqueeze(0), vq.to(vt.device).transpose(0, 1).unsqueeze(0)

res = {m: [] for m in ("fp8", "giga_5b5b", "giga_4b4b")}
plen = 8128
with torch.no_grad():
    for seq in docs:
        inp = seq[:-1].unsqueeze(0).to(mdl.device)
        pref = mdl(input_ids=inp[:, :plen], use_cache=True)
        pkv = _extract(pref.past_key_values, plen)
        ref_l = mdl(input_ids=inp[:, plen:], past_key_values=_cache(pkv), use_cache=False).logits.float()
        p_ref, lp_ref = F.softmax(ref_l, -1), F.log_softmax(ref_l, -1)
        for m in ("fp8", "giga_5b5b", "giga_4b4b"):
            qkv = [(_fp8(k), _fp8(v)) if m == "fp8" else _giga(k, v, m) for k, v in pkv]
            ql = mdl(input_ids=inp[:, plen:], past_key_values=_cache(qkv), use_cache=False).logits.float()
            res[m].append(float((p_ref * (lp_ref - F.log_softmax(ql, -1))).sum(-1).mean().item()))

out = {"gpu": torch.cuda.get_device_name(0), "sm": "sm_" + "".join(map(str, torch.cuda.get_device_capability(0))), "model": model_id, "n_docs": len(docs), "kld_8k": {m: round(sum(v) / max(len(v), 1), 6) for m, v in res.items()}}
Path(out_p).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY
fi

log "Waiting for background prefetch (${THINKING_HF} + ${QWEN38_MTP_HF} + ${VENV_LAT})..."
wait "${PREFETCH_PID}" || true

# ---------------------------------------------------------------------------
# Phase 3: Native FP8-MMA giga_4b4b Thinking (Neyman-B+: AIME25x10, GPQAx2, MATH500x2, LCB-v6x2)
# ---------------------------------------------------------------------------
log "Running Neyman-B+ Thinking (${THINKING_HF}) on native FP8-MMA sm_120 for arms: ${THINKING_ARMS}"
IFS=',' read -r -a t_arms <<< "${THINKING_ARMS}"
for arm in "${t_arms[@]}"; do
  t_dir="${OUT_DIR}/thinking_neyman_bplus/${arm}"
  mkdir -p "${t_dir}"
  if [[ "${arm}" == giga_* || "${arm}" == manifold_* ]]; then
    env_prefix="GIGAKV_PROFILE=enterprise VLLM_MANIFOLD_AUTO_DEMOTE=0 GIGAKV_AUTO_ABSORB_RV=1 GIGAKV_5B_FP8_MMA=0"
  else
    env_prefix="-u GIGAKV_PROFILE -u MANIFOLD_KV_PROFILE -u GIGAKV_DTYPE -u MANIFOLD_KV -u GIGA_KV -u GIGAKV_AUTO_ABSORB_RV"
  fi
  for spec in "aime25:10:1" "gpqa_diamond_zeroshot:2:2" "hendrycks_math500:2:3" "livecodebench_v6:2:4"; do
    IFS=':' read -r task n_reps bid <<< "${spec}"
    for rep in $(seq 0 $((n_reps - 1))); do
      rep_dir="${t_dir}/${task}_r${rep}"
      if [[ -d "${rep_dir}" ]] && find "${rep_dir}" -name 'results_*.json' -print -quit 2>/dev/null | grep -q . && [[ "${OVERWRITE}" != "1" ]]; then
        log "[Thinking skip/resume] ${arm}/${task}_r${rep}"
        continue
      fi
      mkdir -p "${rep_dir}"
      seed=$((1000 * bid + rep))
      # shellcheck disable=SC2086
      env ${env_prefix} "${LM_EVAL_RH}" --model vllm \
        --model_args "pretrained=${THINKING_HF},tensor_parallel_size=1,kv_cache_dtype=${arm},gpu_memory_utilization=${GPU_MEM},max_model_len=40960,seed=${seed}" \
        --tasks "${task}" \
        --gen_kwargs "temperature=0.6,top_p=0.95,max_gen_toks=32768" \
        --batch_size auto \
        --output_path "${rep_dir}" || log "WARN: ${task} r${rep} exited non-zero"
    done
  done
done

# ---------------------------------------------------------------------------
# Phase 4: Yeasah Qwen3.8-27B MTP 3rd-position acceptance check (vLLM 0.36.0, ~10m)
# ---------------------------------------------------------------------------
MTP_JSON="${OUT_DIR}/yeasah_qwen38_mtp.json"
if [[ -x "${VENV_LAT}/bin/vllm" && ( ! -f "${MTP_JSON}" || "${OVERWRITE}" == "1" ) ]]; then
  log "Running Yeasah ${QWEN38_MTP_HF} MTP 3rd-pos acceptance check (vLLM ${VLLM_LATEST_VER})..."
  "${VENV_LAT}/bin/python" - "${QWEN38_MTP_HF}" "${MTP_JSON}" "${PORT}" "${VENV_LAT}/bin/vllm" <<'PY'
import json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path

model_hf, out_p, port, vllm_bin = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
results = {"model": model_hf, "arms": {}}
for arm in ("fp8", "giga_5b5b", "giga_4b4b", "giga_2b2b"):
    env = dict(os.environ)
    if arm.startswith("giga_"):
        env.update({"GIGAKV_PROFILE": "enterprise", "VLLM_MANIFOLD_AUTO_DEMOTE": "0", "GIGAKV_AUTO_ABSORB_RV": "1", "GIGAKV_5B_FP8_MMA": "0"})
    else:
        for _k in ("GIGAKV_PROFILE", "MANIFOLD_KV_PROFILE", "GIGAKV_DTYPE", "MANIFOLD_KV", "GIGA_KV", "GIGAKV_AUTO_ABSORB_RV"):
            env.pop(_k, None)
    log_p = out_p.parent / f"qwen38_mtp_{arm}.log"
    cmd = [
        vllm_bin, "serve", model_hf,
        "--kv-cache-dtype", arm,
        "--gpu-memory-utilization", "0.90",
        "--max-model-len", "16384",
        "--speculative-config", '{"method":"mtp","num_speculative_tokens":3}',
        "--port", str(port),
    ]
    with open(log_p, "w") as lf:
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    ready = False
    for _ in range(240):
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
        for i in range(16):
            body = json.dumps({
                "model": model_hf,
                "prompt": f"Write a concise Python function to solve problem {i}: compute prime factors and return sorted list.\n```python\n",
                "max_tokens": 192,
                "temperature": 0.0,
            }).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body, headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=60).read()
            except Exception as exc:
                print(f"WARN prompt {i}: {exc}", flush=True)
        try:
            metrics_txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10).read().decode()
        except Exception:
            metrics_txt = ""
        pos_rates = re.findall(r'spec_decode_num_accepted_tokens_per_pos\{[^}]*position="(\d+)"[^}]*\}\s+([\d.eE+-]+)', metrics_txt)
        drafts = re.search(r"spec_decode_num_drafts[^\n]*\s+([\d.eE+-]+)", metrics_txt)
        results["arms"][arm] = {
            "ready": True,
            "num_drafts": float(drafts.group(1)) if drafts else None,
            "accepted_per_pos": {p: float(v) for p, v in pos_rates},
        }
    else:
        results["arms"][arm] = {"ready": False, "log_tail": log_p.read_text(errors="replace")[-1000:]}
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()

tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(results, indent=2) + "\n")
tmp.replace(out_p)
print(json.dumps(results, indent=2))
PY
fi

log "Box 3 (CloudRift 1x RTX PRO 6000 Accuracy + Yeasah MTP) complete! Saved under ${OUT_DIR}. TERMINATE VIA rift IMMEDIATELY!"
