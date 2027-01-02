#!/usr/bin/env bash
# Box 2 — Blackwell 2x RTX PRO 6000 96GB (sm_120, 192 GB, TP=2) Llama-3.3-70B Perf + 8K KLD
# Target: CloudRift `rtxpro6000-7-72-750-xam.2` ($3.98/hr, 14 vCPU, 144 GiB RAM, 1.59 TB NVMe)
# Target runtime: ~74 min (1.23 hr) | Est. CloudRift cost: ~$4.91
#
# Runs natively on CloudRift bare Ubuntu VMs (`riftuser`, managed uv Python 3.12 with Python.h)
# OR inside a prebuilt `vllm/vllm-openai:v0.36.0` (x86_64/arm64) container. Zero Vast.ai assumptions.
#
# Usage:
#   bash benchmarks/boxes/run_box2_pro6000_70b.sh [OUT_DIR]

set -euo pipefail

WORK_ROOT="${WORK_ROOT:-${HOME}/gigakv_work}"
OUT_DIR="${1:-${WORK_ROOT}/results/box2_pro6000_70b}"
MODEL_KEY="llama_70b"
MODEL_HF="${BOX2_MODEL_HF:-meta-llama/Llama-3.3-70B-Instruct}"
GPU_MEM="${BOX2_GPU_MEM:-0.92}"
MAX_LEN="${BOX2_MAX_LEN:-32768}"
PORT="${BOX2_PORT:-8199}"
TRIALS_INF="${BOX2_TRIALS_INF:-3}"
NP_8K_UNSAT="${BOX2_NP_8K_UNSAT:-64}"
NP_8K_INF="${BOX2_NP_8K_INF:-100}"
GIGAKV_VER="${GIGAKV_VER:-0.5.6}"
VLLM_VER="${VLLM_VER:-0.36.0}"
OVERWRITE="${OVERWRITE:-0}"

export PATH="${HOME}/.local/bin:${PATH}"
export HF_HOME="${HF_HOME:-${WORK_ROOT}/hf_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${WORK_ROOT}/triton_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUT_DIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}"

ACTIVE_SERVER_PID=""
cleanup() {
  if [[ -n "${ACTIVE_SERVER_PID:-}" ]]; then
    kill "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    wait "${ACTIVE_SERVER_PID}" 2>/dev/null || true
    ACTIVE_SERVER_PID=""
  fi
}
trap cleanup EXIT

log() {
  printf '[Box2 %s] %s\n' "$(date -u +'%H:%M:%S')" "$*"
}

if [[ "${MODEL_HF}" == meta-llama/* ]] && [[ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ]] \
   && [[ ! -s "${HF_HOME}/token" ]] && [[ ! -s "${HOME}/.cache/huggingface/token" ]]; then
  log "ERROR: ${MODEL_HF} is a gated Hugging Face model. Export HF_TOKEN before launching Box 2."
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
  uv pip install --python "${vdir}/bin/python" "vllm==${VLLM_VER}" hf_transfer ninja datasets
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
# Phase 0: CloudRift bare-Ubuntu venv bootstrap (or reuse container vLLM) + sm_120 check
# ---------------------------------------------------------------------------
VENV_DIR="${WORK_ROOT}/venv_v36"
if command -v vllm >/dev/null 2>&1 && python3 -c "import vllm; assert vllm.__version__.startswith('${VLLM_VER}')" 2>/dev/null; then
  PY_BIN="$(command -v python3)"
  VLLM_BIN="$(command -v vllm)"
  pip install -q --no-deps "gigakv==${GIGAKV_VER}"
  pip install -q hf_transfer datasets
else
  setup_managed_venv "${VENV_DIR}"
  PY_BIN="${VENV_DIR}/bin/python"
  VLLM_BIN="${VENV_DIR}/bin/vllm"
fi

log "Running 10s sm_120 Blackwell Triton num_stages=3 + FP8-MMA + TP=2 R_v check..."
"${PY_BIN}" - "${OUT_DIR}/stage0_sm120_check.json" <<'PY'
import copy, json, math, sys
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import gigakv, vllm
from gigakv.vllm_ops import (
    absorb_value_rotation_into_model,
    build_rht_matrix,
    get_manifold_preset,
    manifold_paged_decode_attention,
    manifold_store,
    slot_size,
    _should_use_fp8_mma,
)

assert torch.cuda.device_count() >= 2, f"Expected 2 GPUs for TP=2, got {torch.cuda.device_count()}"
assert getattr(torch.version, "hip", None) is None, f"Expected NVIDIA Blackwell CUDA GPUs, got AMD ROCm HIP {torch.version.hip}"
dev = torch.device("cuda:0")
maj, min_ = torch.cuda.get_device_capability(0)
print(f"GPUs={torch.cuda.device_count()}x {torch.cuda.get_device_name(0)} sm_{maj}{min_} vllm={vllm.__version__}")

D, Hq, Hk, T, bs = 128, 32, 4, 128, 64
R = build_rht_matrix(D, dev, seed=1337)
k = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16)
v = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16)
q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
sl = torch.tensor([T], device=dev, dtype=torch.int32)
k_rep = k.float().repeat_interleave(Hq // Hk, dim=1)
v_rep = v.float().repeat_interleave(Hq // Hk, dim=1)
ref = torch.einsum("bht,thd->bhd", (torch.einsum("bhd,thd->bht", q.float(), k_rep) / math.sqrt(D)).softmax(-1), v_rep)

checks = {}
for name in ("giga_4b4b", "giga_5b5b"):
    p = get_manifold_preset(name)
    kv = torch.zeros((4, bs, Hk, slot_size(D, p, bs)), device=dev, dtype=torch.uint8)
    manifold_store(k, v, kv, torch.arange(T, device=dev, dtype=torch.int64), R, p)
    out = manifold_paged_decode_attention(q, kv, bt, sl, R, p, 1.0 / math.sqrt(D), num_splits=1, absorbed_rv=True)
    out_u = torch.matmul(out.float(), R.T)
    cos = F.cosine_similarity(out_u.reshape(-1), ref.reshape(-1), dim=0).item()
    assert torch.isfinite(out).all() and cos > 0.985, f"{name} sm_120 failed: cos={cos}"
    checks[name] = {"fp8_mma": _should_use_fp8_mma(p, dev, tile_t=64, m_act=8), "cos": round(cos, 5)}

class UnquantizedLinearMethod:
    pass

class _TP2Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = type("A", (), {"head_size": D, "num_heads": 32, "num_kv_heads": 4})()
        self.qkv_proj = nn.Linear(1024, (32 + 8) * D, bias=False, dtype=torch.float32)
        self.qkv_proj.quant_method = UnquantizedLinearMethod()
        self.o_proj = nn.Linear(32 * D, 1024, bias=False, dtype=torch.float32)
        self.o_proj.quant_method = UnquantizedLinearMethod()

m = nn.Module()
m.config = type("C", (), {"head_dim": D, "num_attention_heads": 64, "num_key_value_heads": 8})()
m.l0 = _TP2Layer().to(dev)
ma = copy.deepcopy(m)
assert absorb_value_rotation_into_model(ma, rotation_matrix=R) == 1
x = torch.randn(1, 16, 1024, device=dev) * 0.1
def _fwd(mod, rv):
    q_, k_, v_ = mod.l0.qkv_proj(x).split([32 * D, 4 * D, 4 * D], dim=-1)
    q_ = q_.view(1, 16, 32, D).transpose(1, 2)
    k_ = k_.view(1, 16, 4, D).transpose(1, 2).repeat_interleave(8, dim=1)
    v_ = v_.view(1, 16, 4, D).transpose(1, 2).repeat_interleave(8, dim=1)
    if rv is not None:
        v_ = v_ @ rv
    o_ = F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)
    if rv is not None:
        o_ = o_ @ rv.T
    return mod.l0.o_proj(o_.transpose(1, 2).reshape(1, 16, 32 * D))
tp2_diff = float((_fwd(m, R) - _fwd(ma, None)).abs().max().item())
assert tp2_diff < 1e-4

out = {"gpu": torch.cuda.get_device_name(0), "sm": f"sm_{maj}{min_}", "triton_checks": checks, "tp2_rv_max_diff": tp2_diff}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
PY

log "Prefetching ${MODEL_HF} (141 GB) into ${HF_HOME} via hf_transfer..."
"${PY_BIN}" - "${MODEL_HF}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], ignore_patterns=["*.pt", "*.bin", "original/*"])
print("Prefetch complete:", sys.argv[1])
PY

# ---------------------------------------------------------------------------
# Phase 1: Fast 10-doc (630-pos, SE < 5e-5) shared-prefix 8K full-vocab KLD (~6 min)
# ---------------------------------------------------------------------------
KLD_JSON="${OUT_DIR}/llama70b_kld_8k.json"
if [[ ! -f "${KLD_JSON}" || "${OVERWRITE}" == "1" ]]; then
  log "Running 10-doc shared-prefix 8K full-vocab KLD on ${MODEL_HF}..."
  "${PY_BIN}" - "${MODEL_HF}" "${KLD_JSON}" <<'PY'
import json, math, sys, time
from pathlib import Path
import torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache
from gigakv.codec import encode as giga_encode, decode as giga_decode
from gigakv.layout import PRESETS

t0 = time.time()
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

vals = {m: [] for m in ("fp8", "giga_5b5b", "giga_4b4b")}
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
            per_tok = (p_ref * (lp_ref - F.log_softmax(ql, -1))).sum(-1).squeeze(0)
            vals[m].extend(per_tok.tolist())

summary = {}
for m, xs in vals.items():
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / max(len(xs) - 1, 1)
    summary[m] = {"kld": round(mean, 6), "se": round(math.sqrt(var / len(xs)), 6), "n_positions": len(xs)}

out = {"model": model_id, "gpu": torch.cuda.get_device_name(0), "n_docs": len(docs), "elapsed_s": round(time.time() - t0, 1), "kld_8k": summary}
tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(out, indent=2) + "\n")
tmp.replace(out_p)
print(json.dumps(out, indent=2))
PY
fi

# ---------------------------------------------------------------------------
# Phase 2: 4-arm TP=2 Serving Perf (vLLM v0.36.0, 1 server boot/arm) + Latency
# ---------------------------------------------------------------------------
for arm in auto fp8 giga_5b5b giga_4b4b; do
  arm_dir="${OUT_DIR}/vllm-latest/${MODEL_KEY}/${arm}"
  mkdir -p "${arm_dir}"
  out_1k="${arm_dir}/serve_1024_512.json"
  out_8k="${arm_dir}/serve_8192_512.json"
  env_str="$(gigakv_env_args "${arm}")"

  if [[ ! -f "${out_1k}" || ! -f "${out_8k}" || "${OVERWRITE}" == "1" ]]; then
    srv_log="${arm_dir}/server.log"
    log "[CloudRift PRO 6000 TP=2 | ${arm}] Booting ${MODEL_HF} ONCE for 1024/512 + 8192/512..."
    # shellcheck disable=SC2086
    env ${env_str} "${VLLM_BIN}" serve "${MODEL_HF}" \
      --tensor-parallel-size 2 \
      --kv-cache-dtype "${arm}" \
      --gpu-memory-utilization "${GPU_MEM}" \
      --max-model-len "${MAX_LEN}" \
      --no-enable-prefix-caching \
      --port "${PORT}" > "${srv_log}" 2>&1 &
    spid=$!
    ACTIVE_SERVER_PID="${spid}"

    ready=0
    for _ in $(seq 1 450); do
      if ! kill -0 "${spid}" 2>/dev/null; then break; fi
      if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
      sleep 2
    done
    if [[ "${ready}" != "1" ]]; then
      log "ERROR: TP=2 server failed for ${arm}. Tail:"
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
          --model "${MODEL_HF}" --tensor-parallel-size 2 \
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

log "Box 2 (CloudRift 2x RTX PRO 6000 Llama-3.3-70B) complete! Saved under ${OUT_DIR}. TERMINATE VIA rift IMMEDIATELY!"
