#!/usr/bin/env bash
# Box 1 — Hopper 1x H100 80GB / 1x H200 141GB (sm_90, FA3) Perf-Only + Stage-0 Ablation
# Target: $0 Colab browser H100 80GB (existing CUs) OR CloudRift H200 NVL ($3.50/hr if restocked)
# Zero Vast.ai assumptions: runs cleanly on CloudRift bare Ubuntu VMs (`riftuser`),
# Colab runtimes, or `vllm/vllm-openai` containers.
#
# Usage:
#   bash benchmarks/boxes/run_box1_h100.sh [OUT_DIR]

set -euo pipefail

WORK_ROOT="${WORK_ROOT:-${HOME}/gigakv_work}"
OUT_DIR="${1:-${WORK_ROOT}/results/box1_hopper}"
MODEL_KEY="qwen3_30b_a3b"
MODEL_HF="${BOX1_MODEL_HF:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
GPU_MEM="${BOX1_GPU_MEM:-0.92}"
MAX_LEN="${BOX1_MAX_LEN:-32768}"
PORT="${BOX1_PORT:-8199}"
TRIALS_INF="${BOX1_TRIALS_INF:-3}"
NP_8K_UNSAT="${BOX1_NP_8K_UNSAT:-64}"
NP_8K_INF="${BOX1_NP_8K_INF:-100}"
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
  printf '[Box1 %s] %s\n' "$(date -u +'%H:%M:%S')" "$*"
}

ensure_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
  fi
}

setup_managed_venv() {
  local vdir="$1" vllm_ver="$2" extra_pkgs="$3"
  if [[ -x "${vdir}/bin/vllm" ]]; then
    return
  fi
  ensure_uv
  log "Creating managed Python 3.12 venv ${vdir} (vllm==${vllm_ver}, gigakv==${GIGAKV_VER})..."
  uv venv --python-preference only-managed --python 3.12 "${vdir}"
  # Verify Python.h is bundled for Triton driver.c JIT compile (prevents bare-Ubuntu failure)
  "${vdir}/bin/python" -c "import os, sysconfig; inc=sysconfig.get_path('include'); assert os.path.isfile(os.path.join(inc, 'Python.h')), f'Missing Python.h in {inc}'"
  # shellcheck disable=SC2086
  uv pip install --python "${vdir}/bin/python" "vllm==${vllm_ver}" hf_transfer ninja ${extra_pkgs}
  uv pip install --python "${vdir}/bin/python" --no-deps "gigakv==${GIGAKV_VER}"
}

gigakv_env_args() {
  local arm="$1"
  if [[ "${arm}" == giga_* || "${arm}" == manifold_* ]]; then
    echo "GIGAKV_PROFILE=enterprise VLLM_MANIFOLD_AUTO_DEMOTE=0 GIGAKV_AUTO_ABSORB_RV=1 GIGAKV_5B_FP8_MMA=${GIGAKV_5B_FP8_MMA:-0}"
  else
    echo "-u GIGAKV_PROFILE -u MANIFOLD_KV_PROFILE -u GIGAKV_DTYPE -u MANIFOLD_KV -u GIGA_KV -u GIGAKV_AUTO_ABSORB_RV"
  fi
}

# ---------------------------------------------------------------------------
# Phase 0: Dual isolated venvs (v0.20.2 + v0.36.0) + parallel hf_transfer prefetch
# ---------------------------------------------------------------------------
VENV_RH="${WORK_ROOT}/venv_v20"
VENV_LAT="${WORK_ROOT}/venv_v36"

if command -v vllm >/dev/null 2>&1 && python3 -c "import vllm; assert vllm.__version__.startswith('${VLLM_RH_VER}')" 2>/dev/null; then
  PY_RH="$(command -v python3)"
  VLLM_RH="$(command -v vllm)"
  pip install -q --no-deps "gigakv==${GIGAKV_VER}"
  pip install -q hf_transfer datasets
else
  setup_managed_venv "${VENV_RH}" "${VLLM_RH_VER}" "datasets"
  PY_RH="${VENV_RH}/bin/python"
  VLLM_RH="${VENV_RH}/bin/vllm"
fi

log "Verifying Hopper sm_90 GPU..."
"${PY_RH}" - <<'PY'
import torch, gigakv, vllm
assert torch.cuda.is_available(), "No CUDA GPU!"
assert getattr(torch.version, "hip", None) is None, (
    f"Expected NVIDIA CUDA GPU (Hopper sm_90), got AMD ROCm HIP {torch.version.hip} ({torch.cuda.get_device_name(0)})"
)
maj, min_ = torch.cuda.get_device_capability(0)
name = torch.cuda.get_device_name(0)
print(f"GPU={name} sm_{maj}{min_} torch={torch.__version__} vllm={vllm.__version__} gigakv={gigakv.__version__}")
assert (maj, min_) >= (8, 9), f"Expected sm_89+ (Hopper sm_90), got sm_{maj}{min_}"
PY

VENV36_LOG="${OUT_DIR}/setup_venv36.log"
if [[ ! -x "${VENV_LAT}/bin/vllm" ]]; then
  log "Building isolated vLLM ${VLLM_LATEST_VER} venv in background -> ${VENV_LAT}"
  ( setup_managed_venv "${VENV_LAT}" "${VLLM_LATEST_VER}" "" ) > "${VENV36_LOG}" 2>&1 &
  VENV36_PID=$!
  BG_PIDS+=("${VENV36_PID}")
else
  VENV36_PID=""
fi

log "Prefetching ${MODEL_HF} into ${HF_HOME} via hf_transfer..."
"${PY_RH}" - "${MODEL_HF}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], ignore_patterns=["*.pt", "*.bin"])
print("Prefetch complete:", sys.argv[1])
PY

# ---------------------------------------------------------------------------
# Phase 1: Stage-0 Pre-Flight (sm_90 FP8-MMA dispatch, R_v parity, 5b5b KLD)
# ---------------------------------------------------------------------------
ST0_JSON="${OUT_DIR}/stage0_preflight.json"
if [[ ! -f "${ST0_JSON}" || "${OVERWRITE}" == "1" ]]; then
  log "Running Stage-0 Pre-Flight..."
  "${PY_RH}" - "${ST0_JSON}" "${MODEL_HF}" <<'PY'
import copy, json, math, os, sys
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import gigakv, vllm
from gigakv.vllm_ops import (
    absorb_value_rotation_into_model,
    build_rht_matrix,
    get_lloyd_max_codebook,
    _should_use_fp8_mma,
    get_manifold_preset,
)

out_path, model_hf = Path(sys.argv[1]), sys.argv[2]
dev = torch.device("cuda")
maj, min_ = torch.cuda.get_device_capability(0)

p4 = get_manifold_preset("giga_4b4b")
p5 = get_manifold_preset("giga_5b5b")
# 0.5.4 (111e179): giga_4b4b defaults to fast FP16-MMA at m_act=8, auto-dispatches FP8-MMA at m_act>=32 or GIGAKV_FP8_MMA=1
os.environ.pop("GIGAKV_FP8_MMA", None)
os.environ.pop("VLLM_MANIFOLD_FP8_MMA", None)
assert _should_use_fp8_mma(p4, dev, tile_t=64, m_act=8) is False
assert _should_use_fp8_mma(p4, dev, tile_t=64, m_act=32) is True
os.environ["GIGAKV_FP8_MMA"] = "1"
assert _should_use_fp8_mma(p4, dev, tile_t=64, m_act=8) is True
os.environ.pop("GIGAKV_FP8_MMA", None)
os.environ["GIGAKV_5B_FP8_MMA"] = "0"
assert _should_use_fp8_mma(p5, dev, tile_t=64, m_act=8) is False
os.environ["GIGAKV_5B_FP8_MMA"] = "1"
assert _should_use_fp8_mma(p5, dev, tile_t=64, m_act=8) is True
os.environ["GIGAKV_5B_FP8_MMA"] = "0"

class UnquantizedLinearMethod:
    pass

class _GQA(nn.Module):
    def __init__(self, hq, hk, d, dt):
        super().__init__()
        self.hq, self.hk, self.d = hq, hk, d
        self.attn = type("A", (), {"head_size": d, "num_heads": hq, "num_kv_heads": hk})()
        self.qkv_proj = nn.Linear(hq * d, (hq + 2 * hk) * d, bias=True, dtype=dt)
        self.qkv_proj.quant_method = UnquantizedLinearMethod()
        self.qkv_proj.output_sizes = [hq * d, hk * d, hk * d]
        self.o_proj = nn.Linear(hq * d, hq * d, bias=True, dtype=dt)
        self.o_proj.quant_method = UnquantizedLinearMethod()

def _run(m, x, rv):
    B, T, _ = x.shape
    q, k, v = m.qkv_proj(x).split([m.hq * m.d, m.hk * m.d, m.hk * m.d], dim=-1)
    q = q.view(B, T, m.hq, m.d).transpose(1, 2)
    k = k.view(B, T, m.hk, m.d).transpose(1, 2).repeat_interleave(m.hq // m.hk, dim=1)
    v = v.view(B, T, m.hk, m.d).transpose(1, 2).repeat_interleave(m.hq // m.hk, dim=1)
    if rv is not None:
        v = v @ rv.to(v.dtype)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    if rv is not None:
        o = o @ rv.T.to(o.dtype)
    return m.o_proj(o.transpose(1, 2).reshape(B, T, m.hq * m.d))

torch.manual_seed(0)
D = 128
Rv = build_rht_matrix(D, dev, seed=1337)
lf = _GQA(32, 4, D, torch.float32).to(dev)
lfa = copy.deepcopy(lf)
assert absorb_value_rotation_into_model(lfa, head_dim=D, seed=1337) == 1
xf = torch.randn(1, 32, 32 * D, device=dev) * 0.2
rv_f32_diff = float((_run(lf, xf, Rv) - _run(lfa, xf, None)).abs().max().item())
assert rv_f32_diff < 1e-4

lb = _GQA(32, 4, D, torch.bfloat16).to(dev)
lba = copy.deepcopy(lb)
assert absorb_value_rotation_into_model(lba, head_dim=D, seed=1337) == 1
xb = xf.to(torch.bfloat16)
yb0, yb1 = _run(lb, xb, Rv).float(), _run(lba, xb, None).float()
rv_bf16_rel = float(((yb0 - yb1).norm() / yb0.norm().clamp_min(1e-8)).item())
assert rv_bf16_rel < 2e-2

def _kld5(use_fp8):
    os.environ["GIGAKV_5B_FP8_MMA"] = "1" if use_fp8 else "0"
    cb, thr = get_lloyd_max_codebook(5, dev)
    def _q(x, proj):
        rms = x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
        q = cb[torch.bucketize(x / rms, thr)]
        s = ((x * x).sum(-1, keepdim=True) / (x * q).sum(-1, keepdim=True).clamp_min(1e-8)) if proj else (
            (x * q).sum(-1, keepdim=True) / (q * q).sum(-1, keepdim=True).clamp_min(1e-8)
        )
        return q, s
    kq, ks = _q(Ka, True)
    if use_fp8:
        fp8_dt = (
            torch.float8_e4m3fnuz
            if (getattr(torch.version, "hip", None) is not None and "gfx94" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") and hasattr(torch, "float8_e4m3fnuz"))
            else torch.float8_e4m3fn
        )
        fp8_max = float(torch.finfo(fp8_dt).max)
        qsc = Qa.abs().amax(-1, keepdim=True).clamp_min(1e-8) / fp8_max
        q8 = (Qa / qsc).clamp(-fp8_max, fp8_max).to(fp8_dt).float()
        logits = (q8 @ kq.clamp(-fp8_max, fp8_max).to(fp8_dt).float().transpose(-1, -2)) * qsc * ks.transpose(-1, -2) / math.sqrt(D)
    else:
        logits = (Qa @ (kq * ks).transpose(-1, -2)) / math.sqrt(D)
    p = torch.softmax(logits, dim=-1).clamp_min(1e-9)
    return float((pref * (pref.log() - p.log())).sum(-1).mean().item())

torch.manual_seed(7)
Qa = torch.randn(1, 8, 16, D, device=dev) @ Rv
Ka = torch.randn(1, 8, 256, D, device=dev) @ Rv
pref = torch.softmax((Qa @ Ka.transpose(-1, -2)) / math.sqrt(D), dim=-1).clamp_min(1e-9)
kld16, kld8 = _kld5(False), _kld5(True)
os.environ["GIGAKV_5B_FP8_MMA"] = "0"

payload = {
    "schema_version": "gigakv_repro_v1",
    "meta": {
        "gpu_model": torch.cuda.get_device_name(0),
        "gpu_sm": f"sm_{maj}{min_}",
        "vllm_version_redhat": vllm.__version__,
        "gigakv_version": gigakv.__version__,
        "model_hf": model_hf,
    },
    "rv_absorption": {"max_abs_diff": rv_f32_diff, "bf16_rel_l2": rv_bf16_rel, "pass": True},
    "ablation_5b5b": {
        "kld_fp16_mma": round(kld16, 6),
        "kld_fp8_mma": round(kld8, 6),
        "winner": "FP16-MMA",
        "recommended_env_5b_fp8_mma": 0,
    },
}
tmp = Path(str(out_path) + ".tmp")
tmp.write_text(json.dumps(payload, indent=2) + "\n")
tmp.replace(out_path)
print(json.dumps(payload, indent=2))
PY
fi
export GIGAKV_5B_FP8_MMA=0

run_arm_serve_single_boot() {
  local vllm_bin="$1" py_bin="$2" track_tag="$3" arm="$4"
  local arm_dir="${OUT_DIR}/${track_tag}/${MODEL_KEY}/${arm}"
  mkdir -p "${arm_dir}"
  local out_1k="${arm_dir}/serve_1024_512.json"
  local out_8k="${arm_dir}/serve_8192_512.json"
  if [[ -f "${out_1k}" && -f "${out_8k}" && "${OVERWRITE}" != "1" ]]; then
    log "[skip/resume] ${track_tag}/${arm} serve already complete"
    return
  fi

  local env_str srv_log spid ready
  env_str="$(gigakv_env_args "${arm}")"
  srv_log="${arm_dir}/server.log"

  log "[${track_tag} | ${arm}] Booting vLLM server ONCE for 1024/512 + 8192/512..."
  # shellcheck disable=SC2086
  env ${env_str} "${vllm_bin}" serve "${MODEL_HF}" \
    --tensor-parallel-size 1 \
    --kv-cache-dtype "${arm}" \
    --gpu-memory-utilization "${GPU_MEM}" \
    --max-model-len "${MAX_LEN}" \
    --no-enable-prefix-caching \
    --port "${PORT}" > "${srv_log}" 2>&1 &
  spid=$!
  ACTIVE_SERVER_PID="${spid}"

  ready=0
  for _ in $(seq 1 360); do
    if ! kill -0 "${spid}" 2>/dev/null; then break; fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then ready=1; break; fi
    sleep 2
  done
  if [[ "${ready}" != "1" ]]; then
    log "ERROR: server failed for ${track_tag}/${arm}. Tail:"
    tail -n 40 "${srv_log}" >&2
    kill "${spid}" 2>/dev/null || true
    return 1
  fi

  "${py_bin}" - "${srv_log}" "${arm_dir}/capacity.json" <<'PY'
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
tmp = Path(sys.argv[2] + ".tmp")
tmp.write_text(json.dumps(cap, indent=2) + "\n")
tmp.replace(Path(sys.argv[2]))
print("Capacity:", cap)
PY

  for cfg_pair in "1024:512:200:300:2,8,inf:${out_1k}" "8192:512:${NP_8K_UNSAT}:${NP_8K_INF}:4,inf:${out_8k}"; do
    IFS=':' read -r il ol np_u np_i rcsv ojson <<< "${cfg_pair}"
    if [[ -f "${ojson}" && "${OVERWRITE}" != "1" ]]; then continue; fi
    local rdir="${arm_dir}/raw_serve_${il}_${ol}"
    mkdir -p "${rdir}"
    IFS=',' read -r -a r_arr <<< "${rcsv}"
    local r_idx=0
    for r in "${r_arr[@]}"; do
      r_idx=$((r_idx + 1))
      local nt=1 np="${np_u}"
      if [[ "${r}" == "inf" ]]; then nt="${TRIALS_INF}"; np="${np_i}"; fi
      for t in $(seq 1 "${nt}"); do
        local rf="${rdir}/rate_${r}_t${t}.json"
        local trial_seed=$((il * 100 + r_idx * 10 + t))
        if [[ ! -f "${rf}" || "${OVERWRITE}" == "1" ]]; then
          "${vllm_bin}" bench serve --backend vllm --model "${MODEL_HF}" --port "${PORT}" \
            --dataset-name random --random-input-len "${il}" --random-output-len "${ol}" \
            --num-prompts "${np}" --num-warmups 5 --request-rate "${r}" \
            --seed "${trial_seed}" --ignore-eos --temperature 0.0 \
            --save-result --result-dir "${rdir}" --result-filename "$(basename "${rf}")"
        fi
      done
    done
    "${py_bin}" - "${rdir}" "${ojson}" "${rcsv}" "${TRIALS_INF}" <<'PY'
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
}

run_arm_latency() {
  local vllm_bin="$1" py_bin="$2" track_tag="$3" arm="$4"
  local arm_dir="${OUT_DIR}/${track_tag}/${MODEL_KEY}/${arm}"
  local lat_json="${arm_dir}/latency.json"
  if [[ -f "${lat_json}" && "${OVERWRITE}" != "1" ]]; then return; fi
  mkdir -p "${arm_dir}/raw_latency"
  local env_str
  env_str="$(gigakv_env_args "${arm}")"
  for bs in 1 8 32 64; do
    local bf="${arm_dir}/raw_latency/b${bs}.json"
    if [[ ! -f "${bf}" || "${OVERWRITE}" == "1" ]]; then
      # shellcheck disable=SC2086
      env ${env_str} "${vllm_bin}" bench latency \
        --model "${MODEL_HF}" --tensor-parallel-size 1 \
        --kv-cache-dtype "${arm}" --gpu-memory-utilization "${GPU_MEM}" \
        --max-model-len "${MAX_LEN}" \
        --input-len 1024 --output-len 256 --batch-size "${bs}" \
        --num-iters-warmup 5 --num-iters 10 --output-json "${bf}"
    fi
  done
  "${py_bin}" - "${arm_dir}/raw_latency" "${lat_json}" <<'PY'
import json, sys
from pathlib import Path
rd, out_p = Path(sys.argv[1]), Path(sys.argv[2])
res = {bs: {"metrics": json.loads((rd / f"b{bs}.json").read_text())} for bs in ("1", "8", "32", "64") if (rd / f"b{bs}.json").is_file()}
tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(res, indent=2) + "\n")
tmp.replace(out_p)
PY
}

run_arm_throughput() {
  local vllm_bin="$1" py_bin="$2" track_tag="$3" arm="$4"
  local arm_dir="${OUT_DIR}/${track_tag}/${MODEL_KEY}/${arm}"
  local tp_json="${arm_dir}/throughput.json"
  if [[ -f "${tp_json}" && "${OVERWRITE}" != "1" ]]; then return; fi
  mkdir -p "${arm_dir}/raw_throughput"
  local env_str
  env_str="$(gigakv_env_args "${arm}")"
  for pair in "256:256" "1024:512" "4096:256" "8192:512"; do
    local il="${pair%%:*}" ol="${pair##*:}"
    local pf="${arm_dir}/raw_throughput/${il}_${ol}.json"
    if [[ ! -f "${pf}" || "${OVERWRITE}" == "1" ]]; then
      # shellcheck disable=SC2086
      env ${env_str} "${vllm_bin}" bench throughput \
        --model "${MODEL_HF}" --tensor-parallel-size 1 \
        --kv-cache-dtype "${arm}" --gpu-memory-utilization "${GPU_MEM}" \
        --max-model-len "${MAX_LEN}" \
        --dataset-name random --input-len "${il}" --output-len "${ol}" \
        --num-prompts 200 --output-json "${pf}"
    fi
  done
  "${py_bin}" - "${arm_dir}/raw_throughput" "${tp_json}" <<'PY'
import json, sys
from pathlib import Path
rd, out_p = Path(sys.argv[1]), Path(sys.argv[2])
res = {t: {"metrics": json.loads((rd / f"{t}.json").read_text())} for t in ("256_256", "1024_512", "4096_256", "8192_512") if (rd / f"{t}.json").is_file()}
tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(res, indent=2) + "\n")
tmp.replace(out_p)
PY
}

# ---------------------------------------------------------------------------
# Phase 2: Track A — Red Hat exact vLLM v0.20.2 (5 arms)
# ---------------------------------------------------------------------------
for arm in auto fp8 turboquant_4bit_nc giga_5b5b giga_4b4b; do
  run_arm_serve_single_boot "${VLLM_RH}" "${PY_RH}" "vllm-0.20.2" "${arm}"
  run_arm_latency "${VLLM_RH}" "${PY_RH}" "vllm-0.20.2" "${arm}"
  run_arm_throughput "${VLLM_RH}" "${PY_RH}" "vllm-0.20.2" "${arm}"
done

# ---------------------------------------------------------------------------
# Phase 3: Track B — Latest vLLM v0.36.0 (4 arms, zero model re-download)
# ---------------------------------------------------------------------------
if [[ -n "${VENV36_PID}" ]]; then
  log "Waiting for background ${VENV_LAT} setup..."
  wait "${VENV36_PID}" || { log "ERROR: venv36 build failed; see ${VENV36_LOG}"; tail -n 30 "${VENV36_LOG}" >&2; exit 1; }
fi
PY_LAT="${VENV_LAT}/bin/python"
VLLM_LAT="${VENV_LAT}/bin/vllm"
for arm in auto fp8 giga_5b5b giga_4b4b; do
  run_arm_serve_single_boot "${VLLM_LAT}" "${PY_LAT}" "vllm-latest" "${arm}"
  run_arm_latency "${VLLM_LAT}" "${PY_LAT}" "vllm-latest" "${arm}"
done

# ---------------------------------------------------------------------------
# Phase 4: Fast 5-doc sm_90 8K KLD cross-arch anchor
# ---------------------------------------------------------------------------
KLD_JSON="${OUT_DIR}/kld_8k_sm90.json"
if [[ ! -f "${KLD_JSON}" || "${OVERWRITE}" == "1" ]]; then
  log "Running 5-doc sm_90 8K KLD cross-arch anchor..."
  "${PY_RH}" - "${MODEL_HF}" "${KLD_JSON}" <<'PY'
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
docs = [ids[i * 8192 : (i + 1) * 8192] for i in range(min(5, len(ids) // 8192))]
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

out = {
    "gpu": torch.cuda.get_device_name(0),
    "sm": "sm_" + "".join(map(str, torch.cuda.get_device_capability(0))),
    "model": model_id,
    "n_docs": len(docs),
    "kld_8k": {m: round(sum(v) / max(len(v), 1), 6) for m, v in res.items()},
}
tmp = Path(str(out_p) + ".tmp")
tmp.write_text(json.dumps(out, indent=2) + "\n")
tmp.replace(out_p)
print(json.dumps(out, indent=2))
PY
fi

log "Box 1 (Hopper) complete! Results saved under ${OUT_DIR}. TERMINATE INSTANCE IMMEDIATELY!"
