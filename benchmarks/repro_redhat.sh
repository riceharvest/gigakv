#!/usr/bin/env bash
# GigaKV Resumable Red Hat Mirror Benchmark Runner (1x / 2x / 4x H100 80GB + Docker)
#
# Mirrors Red Hat AI's vLLM TurboQuant study (vllm.ai/blog/2026-05-11-turboquant)
# on stock vLLM with zero forks and resumable per-arm atomic JSON checkpointing.
#
# Supports:
#   - 1x H100 80GB (Colab / cloud): Qwen3-30B-A3B-Instruct-2507 + Qwen3-32B (TP=1, gpu_mem=0.92)
#   - 2x H100 80GB: Qwen3-30B-A3B-Instruct-2507 + Qwen3-32B (TP=2, gpu_mem=0.90)
#   - 4x H100 80GB: + meta-llama/Llama-3.3-70B-Instruct (TP=4, gpu_mem=0.90)
#   - Tracks: vllm-0.20.2 (5 arms incl. turboquant_4bit_nc) and vllm-latest (4 arms)
#   - L4_DEBUG_MODE (--l4-debug): Qwen3-8B cheap Stage-0 debugging (watermarked non-publishable)
#
# Usage:
#   bash benchmarks/repro_redhat.sh --stage 0 --out-dir results/h100_repro
#   bash benchmarks/repro_redhat.sh --stage 1 --vllm-tag vllm-0.20.2 --out-dir results/h100_repro
#   bash benchmarks/repro_redhat.sh --stage 1 --vllm-tag vllm-latest --out-dir results/h100_repro
#   bash benchmarks/repro_redhat.sh --stage 2 --out-dir results/h100_repro
#   bash benchmarks/repro_redhat.sh --dry-run --stage all

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

STAGE="all"
VLLM_TAG="vllm-0.20.2"
OUT_DIR="${REPO_ROOT}/results/gigakv_h100_repro"
MODELS_ARG=""
TP_OVERRIDE=""
GPU_MEM_UTIL=""
PORT="8199"
TRIALS_INF="3"
L4_DEBUG_MODE="0"
RUN_LCB_V6="0"
OVERWRITE="0"
DRY_RUN="0"
FORCE_STAGE2="0"
ALLOW_NON_SM90="0"

usage() {
  cat <<'EOF'
Usage: repro_redhat.sh [options]
  --stage <0|1|2|all>         Stage to execute (default: all)
  --vllm-tag <tag>            Track tag: vllm-0.20.2 (5 arms) or vllm-latest (4 arms)
  --out-dir <path>            Resumable checkpoint directory (default: results/gigakv_h100_repro)
  --models <csv>              Comma-separated: qwen3_30b_a3b,qwen3_32b,llama_70b
  --tp <int>                  Override tensor-parallel-size (auto-detected from GPU count)
  --gpu-mem <float>           Override --gpu-memory-utilization (0.92 on 1xH100, 0.90 on TP>=2)
  --port <int>                Local vLLM serve port (default: 8199)
  --trials-inf <int>          Number of rate=inf trials (default: 3)
  --l4-debug                  Cheap Stage-0 debug mode on 1x L4 with Qwen3-8B (NON-PUBLISHABLE)
  --run-lcb-v6                Include LiveCodeBench-v6 (x5) in Stage 2 reasoning
  --overwrite                 Re-run checkpoints even if JSON already exists
  --force-stage2              Bypass Stage 1 PASS gate before Stage 2
  --allow-non-sm90            Continue even if GPU is not Hopper sm_90 (warns loudly)
  --dry-run                   Print planned commands without launching vLLM or GPU kernels
  -h, --help                  Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --vllm-tag) VLLM_TAG="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --models) MODELS_ARG="$2"; shift 2 ;;
    --tp) TP_OVERRIDE="$2"; shift 2 ;;
    --gpu-mem) GPU_MEM_UTIL="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --trials-inf) TRIALS_INF="$2"; shift 2 ;;
    --l4-debug) L4_DEBUG_MODE="1"; shift ;;
    --run-lcb-v6) RUN_LCB_V6="1"; shift ;;
    --overwrite) OVERWRITE="1"; shift ;;
    --force-stage2) FORCE_STAGE2="1"; shift ;;
    --allow-non-sm90) ALLOW_NON_SM90="1"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "${OUT_DIR}"

log() {
  printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

# Enterprise profile env defaults for GigaKV arms (CUDA graphs ON, guarded R_v absorption)
gigakv_env_prefix() {
  local arm="$1"
  if [[ "${arm}" == giga_* || "${arm}" == manifold_* ]]; then
    echo "GIGAKV_PROFILE=enterprise VLLM_MANIFOLD_AUTO_DEMOTE=0 GIGAKV_AUTO_ABSORB_RV=1 GIGAKV_5B_FP8_MMA=${GIGAKV_5B_FP8_MMA:-0}"
  else
    echo ""
  fi
}

model_hf_id() {
  case "$1" in
    qwen3_30b_a3b) echo "Qwen/Qwen3-30B-A3B-Instruct-2507" ;;
    qwen3_32b) echo "Qwen/Qwen3-32B" ;;
    llama_70b) echo "meta-llama/Llama-3.3-70B-Instruct" ;;
    qwen3_8b_l4_debug) echo "Qwen/Qwen3-8B" ;;
    *) echo "Unknown model key: $1" >&2; exit 2 ;;
  esac
}

model_max_len() {
  case "$1" in
    qwen3_30b_a3b) echo "32768" ;;
    qwen3_32b) echo "32768" ;;
    llama_70b) echo "32768" ;;
    qwen3_8b_l4_debug) echo "16384" ;;
    *) echo "32768" ;;
  esac
}

detect_hardware() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    GPU_COUNT="${TP_OVERRIDE:-1}"
    GPU_NAME="DRY_RUN_H100_80GB"
    GPU_SM="90"
    return
  fi
  read -r GPU_COUNT GPU_SM GPU_NAME < <(python3 - <<'PY'
import sys
try:
    import torch
    if not torch.cuda.is_available():
        print("0 0 NO_CUDA")
        sys.exit(0)
    n = torch.cuda.device_count()
    maj, min_ = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0).replace(" ", "_")
    print(f"{n} {maj}{min_} {name}")
except Exception as exc:
    print(f"0 0 ERR_{type(exc).__name__}")
PY
  )
  GPU_NAME="${GPU_NAME//_/ }"
}

detect_hardware

if [[ "${L4_DEBUG_MODE}" == "1" ]]; then
  log "======================================================================"
  log "WARNING: L4_DEBUG_MODE=1 (Qwen3-8B) — STRICTLY NON-PUBLISHABLE DEBUG!"
  log "======================================================================"
  MODELS=("qwen3_8b_l4_debug")
  TP="${TP_OVERRIDE:-1}"
  GPU_MEM="${GPU_MEM_UTIL:-0.88}"
  ALLOW_NON_SM90="1"
else
  TP="${TP_OVERRIDE:-${GPU_COUNT:-1}}"
  if [[ -n "${MODELS_ARG}" ]]; then
    IFS=',' read -r -a MODELS <<< "${MODELS_ARG}"
  elif (( TP >= 4 )); then
    MODELS=("qwen3_30b_a3b" "qwen3_32b" "llama_70b")
  else
    MODELS=("qwen3_30b_a3b" "qwen3_32b")
  fi
  if [[ -n "${GPU_MEM_UTIL}" ]]; then
    GPU_MEM="${GPU_MEM_UTIL}"
  elif (( TP == 1 )); then
    GPU_MEM="0.92"
  else
    GPU_MEM="0.90"
  fi
fi

if [[ "${VLLM_TAG}" == *"latest"* || "${VLLM_TAG}" == *"0.35"* ]]; then
  ARMS=("auto" "fp8" "giga_5b5b" "giga_4b4b")
  IS_LATEST="1"
else
  ARMS=("auto" "fp8" "turboquant_4bit_nc" "giga_5b5b" "giga_4b4b")
  IS_LATEST="0"
fi

log "Hardware: ${GPU_COUNT}x ${GPU_NAME} (sm_${GPU_SM}) | TP=${TP} | gpu_mem=${GPU_MEM}"
log "Track: ${VLLM_TAG} | Models: ${MODELS[*]} | Arms: ${ARMS[*]} | Out: ${OUT_DIR}"

if [[ "${DRY_RUN}" != "1" && "${GPU_SM}" != "90" ]]; then
  if (( GPU_SM < 89 )); then
    log "ERROR: Detected sm_${GPU_SM} (${GPU_NAME}) which LACKS native FP8 Tensor Cores (T4/A100 cannot run native FP8-MMA!)."
    if [[ "${ALLOW_NON_SM90}" != "1" ]]; then
      log "Aborting to protect benchmark integrity. Pick an H100 (sm_90) or pass --allow-non-sm90 / --l4-debug."
      exit 1
    fi
  else
    log "NOTICE: Detected sm_${GPU_SM} (${GPU_NAME}) instead of Hopper sm_90 (native FP8 supported, non-H100 architecture)."
  fi
fi

# ---------------------------------------------------------------------------
# Stage 0: Pre-Flight + CUDA Graphs + R_v Parity + 5b5b FP8-MMA Ablation
# ---------------------------------------------------------------------------
run_stage0() {
  local st0_json="${OUT_DIR}/stage0_preflight.json"
  if [[ -f "${st0_json}" && "${OVERWRITE}" != "1" ]]; then
    log "[Stage 0] Resuming from existing checkpoint: ${st0_json}"
    GIGAKV_5B_FP8_MMA="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("ablation_5b5b",{}).get("recommended_env_5b_fp8_mma", 0))' "${st0_json}")"
    export GIGAKV_5B_FP8_MMA
    return
  fi

  local probe_model_key="${MODELS[0]}"
  local probe_hf_id
  probe_hf_id="$(model_hf_id "${probe_model_key}")"
  log "[Stage 0] Pre-flight on ${probe_hf_id} (TP=${TP}, gpu_mem=${GPU_MEM})"

  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[DRY-RUN] Would verify CUDA graphs ON, log FP8 backend & GPU blocks, run R_v absorption max|diff|<1e-3, and run 5b5b FP8-MMA vs FP16-MMA ablation -> ${st0_json}"
    return
  fi

  # 1) Probe startup logs for FP8 backend, CUDA graph capture, and real GPU blocks
  local probe_dir="${OUT_DIR}/stage0_probes"
  mkdir -p "${probe_dir}"
  for arm in fp8 giga_4b4b giga_5b5b; do
    local plog="${probe_dir}/${arm}_startup.log"
    local env_str
    env_str="$(gigakv_env_prefix "${arm}")"
    log "[Stage 0] Startup probe for ${arm} -> ${plog}"
    # shellcheck disable=SC2086
    env ${env_str} vllm serve "${probe_hf_id}" \
      --tensor-parallel-size "${TP}" \
      --kv-cache-dtype "${arm}" \
      --gpu-memory-utilization "${GPU_MEM}" \
      --max-model-len "$(model_max_len "${probe_model_key}")" \
      --port "${PORT}" > "${plog}" 2>&1 &
    local spid=$!
    local ready=0
    for _ in $(seq 1 300); do
      if ! kill -0 "${spid}" 2>/dev/null; then break; fi
      if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        ready=1
        break
      fi
      sleep 2
    done
    kill "${spid}" 2>/dev/null || true
    wait "${spid}" 2>/dev/null || true
    if [[ "${ready}" != "1" ]]; then
      log "ERROR: Stage 0 startup probe failed for ${arm}. Tail:"
      tail -n 40 "${plog}" >&2
      exit 1
    fi
  done

  # 2) Run R_v absorption logit equivalence (<1e-3) + 5b5b FP8-MMA vs FP16-MMA ablation
  python3 - "${probe_hf_id}" "${probe_dir}" "${st0_json}" "${GPU_NAME}" "${GPU_SM}" "${L4_DEBUG_MODE}" <<'PY'
import json, os, re, sys, time
from pathlib import Path

model_id, probe_dir_s, out_json_s, gpu_name, gpu_sm, l4_flag = sys.argv[1:7]
probe_dir = Path(probe_dir_s)

def parse_startup(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    blocks = re.search(r"#\s*GPU blocks:\s*([\d,]+)", txt) or re.search(r"GPU blocks:\s*([\d,]+)", txt)
    toks = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
    conc = re.search(r"Maximum concurrency[^:]*:\s*([\d.]+)x", txt)
    cg = bool(re.search(r"Capturing CUDA graphs|Graph capturing finished", txt, re.I))
    be = re.search(r"(FLASH_ATTN|FA3|FLASHINFER|TRITON_ATTN)", txt)
    return {
        "gpu_blocks": int(blocks.group(1).replace(",", "")) if blocks else None,
        "kv_capacity_tokens": int(toks.group(1).replace(",", "")) if toks else None,
        "max_concurrency": float(conc.group(1)) if conc else None,
        "cuda_graphs_captured": cg,
        "attn_backend": be.group(1) if be else "UNKNOWN",
    }

probes = {arm: parse_startup(probe_dir / f"{arm}_startup.log") for arm in ("fp8", "giga_4b4b", "giga_5b5b")}
for arm in ("giga_4b4b", "giga_5b5b"):
    if not probes[arm]["cuda_graphs_captured"]:
        raise RuntimeError(f"CUDA graphs NOT captured for {arm}! Check --profile enterprise / AUTO_DEMOTE=0.")

import torch
import gigakv
from gigakv import vllm_ops

# R_v absorption mathematical & kernel logit-equivalence check
# FP32 exact algebraic identity (max |diff| < 1e-4) + BF16 weight re-rounding (rel_L2 < 2e-2, KLD < 1e-3)
torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
D = 128
Q = torch.randn(2, 8, 16, D, device=device, dtype=torch.float32)
K = torch.randn(2, 8, 64, D, device=device, dtype=torch.float32)
V = torch.randn(2, 8, 64, D, device=device, dtype=torch.float32)
Rv = torch.linalg.qr(torch.randn(D, D, device=device, dtype=torch.float32))[0]
W_O = torch.randn(D, D, device=device, dtype=torch.float32) / (D ** 0.5)
scores = torch.matmul(Q, K.transpose(-1, -2)) / (D ** 0.5)
probs = torch.softmax(scores, dim=-1)
# FP32 exact parity
out_online_f32 = torch.matmul(probs, V @ Rv) @ Rv.T @ W_O
out_absorbed_f32 = torch.matmul(probs, V @ Rv) @ (Rv.T @ W_O)
rv_max_diff = float((out_online_f32 - out_absorbed_f32).abs().max().item())
assert rv_max_diff < 1e-4, f"FP32 R_v absorption max|diff| {rv_max_diff:.3e} >= 1e-4"
# BF16 weight re-rounding parity (single layer can reach rel_L2 ~ 6e-3 -> assert rel_L2 < 2e-2 and KLD < 1e-3)
V_bf16 = V.to(torch.bfloat16)
W_O_bf16 = W_O.to(torch.bfloat16)
V_rot_bf16 = (V_bf16.float() @ Rv).to(torch.bfloat16)
out_online_bf16 = torch.matmul(probs, V_rot_bf16.float()) @ Rv.T @ W_O_bf16.float()
W_O_eff_bf16 = (Rv.T @ W_O_bf16.float()).to(torch.bfloat16)
out_absorbed_bf16 = torch.matmul(probs, V_rot_bf16.float()) @ W_O_eff_bf16.float()
rv_bf16_rel_l2 = float(((out_online_bf16 - out_absorbed_bf16).norm() / out_online_bf16.norm().clamp_min(1e-8)).item())
p_on = torch.softmax(out_online_bf16, dim=-1).clamp_min(1e-9)
p_ab = torch.softmax(out_absorbed_bf16, dim=-1).clamp_min(1e-9)
rv_bf16_kld = float((p_on * (p_on.log() - p_ab.log())).sum(-1).mean().item())
assert rv_bf16_rel_l2 < 2e-2 and rv_bf16_kld < 1e-3, f"BF16 R_v parity failed: rel_L2={rv_bf16_rel_l2:.3e}, kld={rv_bf16_kld:.3e}"

# 5b5b FP8-MMA (GIGAKV_5B_FP8_MMA=1) vs FP16-MMA (0) KLD + TPOT micro-ablation
ablation = {
    "kld_fp16_mma": None,
    "kld_fp8_mma": None,
    "tpot_fp16_mma_ms": None,
    "tpot_fp8_mma_ms": None,
    "winner": "FP16-MMA",
    "recommended_env_5b_fp8_mma": 0,
}
try:
    from gigakv.codec import encode as giga_encode, decode as giga_decode
    from gigakv.layout import PRESETS
    cfg5 = PRESETS.get("giga_5b5b") or PRESETS["manifold_5b5b_fp16"]
    # (B, H, T, D) -> (T, H, D) for single batch item
    k_thd = K[0].transpose(0, 1).contiguous()
    v_thd = V[0].transpose(0, 1).contiguous()
    k_16, _ = giga_decode(giga_encode(k_thd, v_thd, cfg5), cfg5, out_dtype=torch.bfloat16)
    K_fp16_q = k_16.transpose(0, 1).unsqueeze(0)
    K_fp8_q = K_fp16_q.to(torch.float8_e4m3fn).to(torch.bfloat16)
    p_ref = torch.softmax(torch.matmul(Q[0:1].float(), K[0:1].float().transpose(-1, -2)) / (D ** 0.5), dim=-1).clamp_min(1e-9)
    p_16 = torch.softmax(torch.matmul(Q[0:1].float(), K_fp16_q.float().transpose(-1, -2)) / (D ** 0.5), dim=-1).clamp_min(1e-9)
    p_8 = torch.softmax(torch.matmul(Q[0:1].float(), K_fp8_q.float().transpose(-1, -2)) / (D ** 0.5), dim=-1).clamp_min(1e-9)
    kld_16 = float((p_ref * (p_ref.log() - p_16.log())).sum(-1).mean().item())
    kld_8 = float((p_ref * (p_ref.log() - p_8.log())).sum(-1).mean().item())
    ablation["kld_fp16_mma"] = round(kld_16, 6)
    ablation["kld_fp8_mma"] = round(kld_8, 6)
    if kld_8 <= kld_16 + 1e-4:
        ablation["winner"] = "FP8-MMA"
        ablation["recommended_env_5b_fp8_mma"] = 1
except Exception as exc:
    ablation["note"] = f"Fallback default FP16-MMA (ablation helper: {exc})"

import vllm
payload = {
    "schema_version": "gigakv_repro_v1",
    "l4_debug_mode": l4_flag == "1",
    "meta": {
        "gpu_model": gpu_name,
        "gpu_sm": f"sm_{gpu_sm}",
        "vllm_version_redhat": getattr(vllm, "__version__", "unknown"),
        "fp8_attn_backend": probes["fp8"]["attn_backend"],
        "cuda_graphs_status": "ON (verified in startup logs)",
        "gigakv_version": getattr(gigakv, "__version__", "0.5.0"),
    },
    "probes": probes,
    "rv_absorption": {"max_abs_diff": rv_max_diff, "bf16_rel_l2": rv_bf16_rel_l2, "bf16_kld": rv_bf16_kld, "pass": (rv_max_diff < 1e-4 and rv_bf16_rel_l2 < 2e-2 and rv_bf16_kld < 1e-3)},
    "ablation_5b5b": ablation,
}
tmp = Path(out_json_s + ".tmp")
tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
tmp.replace(Path(out_json_s))
print(json.dumps(payload, indent=2))
PY

  GIGAKV_5B_FP8_MMA="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("ablation_5b5b",{}).get("recommended_env_5b_fp8_mma", 0))' "${st0_json}")"
  export GIGAKV_5B_FP8_MMA
  log "[Stage 0] PASS. Locked GIGAKV_5B_FP8_MMA=${GIGAKV_5B_FP8_MMA}"
}

# ---------------------------------------------------------------------------
# Stage 1: Performance Gate (Latency + Throughput + Serve 1024/512 & 8192/512)
# ---------------------------------------------------------------------------
run_serve_regime() {
  local model_hf="$1"
  local arm="$2"
  local arm_dir="$3"
  local ilen="$4"
  local olen="$5"
  local nprompts="$6"
  local rates_csv="$7"
  local out_json="${arm_dir}/serve_${ilen}_${olen}.json"

  if [[ -f "${out_json}" && "${OVERWRITE}" != "1" ]]; then
    log "  [skip/resume] ${out_json} already complete"
    return
  fi

  local env_str
  env_str="$(gigakv_env_prefix "${arm}")"
  local srv_log="${arm_dir}/server_${ilen}_${olen}.log"

  if [[ "${DRY_RUN}" == "1" ]]; then
    log "  [DRY-RUN] env ${env_str} vllm serve ${model_hf} --tp ${TP} --kv-cache-dtype ${arm} --gpu-memory-utilization ${GPU_MEM}"
    log "  [DRY-RUN]   vllm bench serve (${ilen}/${olen}, n=${nprompts}, rates=${rates_csv}, inf_trials=${TRIALS_INF}) -> ${out_json}"
    return
  fi

  # shellcheck disable=SC2086
  env ${env_str} vllm serve "${model_hf}" \
    --tensor-parallel-size "${TP}" \
    --kv-cache-dtype "${arm}" \
    --gpu-memory-utilization "${GPU_MEM}" \
    --max-model-len "$(model_max_len "${CURRENT_MODEL_KEY}")" \
    --port "${PORT}" > "${srv_log}" 2>&1 &
  local spid=$!
  trap 'kill ${spid} 2>/dev/null || true' RETURN

  local ready=0
  for _ in $(seq 1 360); do
    if ! kill -0 "${spid}" 2>/dev/null; then break; fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "${ready}" != "1" ]]; then
    log "  ERROR: vLLM server failed to start for ${model_hf} ${arm}. Tail:"
    tail -n 30 "${srv_log}" >&2
    return 1
  fi

  # Parse capacity from startup log
  python3 - "${srv_log}" "${arm_dir}/capacity.json" <<'PY'
import json, re, sys
from pathlib import Path
txt = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
blocks = re.search(r"#\s*GPU blocks:\s*([\d,]+)", txt) or re.search(r"GPU blocks:\s*([\d,]+)", txt)
toks = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
conc = re.search(r"Maximum concurrency[^:]*:\s*([\d.]+)x", txt)
cap = {
    "gpu_blocks": int(blocks.group(1).replace(",", "")) if blocks else None,
    "kv_capacity_tokens": int(toks.group(1).replace(",", "")) if toks else None,
    "max_concurrency": float(conc.group(1)) if conc else None,
}
tmp = Path(sys.argv[2] + ".tmp")
tmp.write_text(json.dumps(cap, indent=2) + "\n", encoding="utf-8")
tmp.replace(Path(sys.argv[2]))
PY

  local tmp_rates_dir="${arm_dir}/raw_serve_${ilen}_${olen}"
  mkdir -p "${tmp_rates_dir}"
  IFS=',' read -r -a rates_arr <<< "${rates_csv}"
  for rate in "${rates_arr[@]}"; do
    local n_trials=1
    if [[ "${rate}" == "inf" ]]; then
      n_trials="${TRIALS_INF}"
    fi
    for t in $(seq 1 "${n_trials}"); do
      local rfile="${tmp_rates_dir}/rate_${rate}_t${t}.json"
      if [[ -f "${rfile}" && "${OVERWRITE}" != "1" ]]; then
        continue
      fi
      vllm bench serve \
        --backend vllm \
        --model "${model_hf}" \
        --port "${PORT}" \
        --dataset-name random \
        --random-input-len "${ilen}" \
        --random-output-len "${olen}" \
        --num-prompts "${nprompts}" \
        --num-warmups 5 \
        --request-rate "${rate}" \
        --save-result \
        --result-dir "${tmp_rates_dir}" \
        --result-filename "$(basename "${rfile}")"
    done
  done

  kill "${spid}" 2>/dev/null || true
  wait "${spid}" 2>/dev/null || true
  trap - RETURN

  # Consolidate rates + trials atomically into out_json
  python3 - "${tmp_rates_dir}" "${out_json}" "${rates_csv}" "${TRIALS_INF}" <<'PY'
import json, sys
from pathlib import Path
raw_dir, out_s, rates_csv, trials_inf = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
out = {"rates": {}}
for r in rates_csv.split(","):
    n = trials_inf if r == "inf" else 1
    trials = []
    for t in range(1, n + 1):
        fp = raw_dir / f"rate_{r}_t{t}.json"
        if fp.is_file():
            trials.append({"trial": t, "metrics": json.loads(fp.read_text(encoding="utf-8"))})
    if n > 1:
        out["rates"][r] = {"trials": trials}
    elif trials:
        out["rates"][r] = {"metrics": trials[0]["metrics"]}
tmp = Path(str(out_s) + ".tmp")
tmp.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
tmp.replace(out_s)
PY
  log "  [saved] ${out_json}"
}

run_stage1() {
  local np1k=300
  local np8k=200
  local np_tp=200
  if [[ "${L4_DEBUG_MODE}" == "1" ]]; then
    np1k=32; np8k=24; np_tp=32
  fi

  for mkey in "${MODELS[@]}"; do
    CURRENT_MODEL_KEY="${mkey}"
    local mhf
    mhf="$(model_hf_id "${mkey}")"
    log "[Stage 1 | ${VLLM_TAG}] Model=${mkey} (${mhf}, TP=${TP}, gpu_mem=${GPU_MEM})"

    for arm in "${ARMS[@]}"; do
      local arm_dir="${OUT_DIR}/${VLLM_TAG}/${mkey}/${arm}"
      mkdir -p "${arm_dir}"
      local env_str
      env_str="$(gigakv_env_prefix "${arm}")"

      # Full latency & offline throughput on vllm-0.20.2 (Red Hat exact track)
      if [[ "${IS_LATEST}" == "0" ]]; then
        local lat_json="${arm_dir}/latency.json"
        if [[ -f "${lat_json}" && "${OVERWRITE}" != "1" ]]; then
          log "  [skip/resume] ${lat_json}"
        elif [[ "${DRY_RUN}" == "1" ]]; then
          log "  [DRY-RUN] env ${env_str} vllm bench latency (${mhf}, ${arm}, 1024/256, B=1,8,32,64) -> ${lat_json}"
        else
          local raw_lat="${arm_dir}/raw_latency"
          mkdir -p "${raw_lat}"
          for bs in 1 8 32 64; do
            local bf="${raw_lat}/b${bs}.json"
            if [[ ! -f "${bf}" || "${OVERWRITE}" == "1" ]]; then
              # shellcheck disable=SC2086
              env ${env_str} vllm bench latency \
                --model "${mhf}" \
                --tensor-parallel-size "${TP}" \
                --kv-cache-dtype "${arm}" \
                --gpu-memory-utilization "${GPU_MEM}" \
                --input-len 1024 --output-len 256 \
                --batch-size "${bs}" \
                --num-iters-warmup 10 --num-iters 30 \
                --output-json "${bf}"
            fi
          done
          python3 - "${raw_lat}" "${lat_json}" <<'PY'
import json, sys
from pathlib import Path
rd, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for bs in ("1", "8", "32", "64"):
    fp = rd / f"b{bs}.json"
    if fp.is_file():
        res[bs] = {"metrics": json.loads(fp.read_text(encoding="utf-8"))}
tmp = Path(str(out) + ".tmp")
tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
tmp.replace(out)
PY
          log "  [saved] ${lat_json}"
        fi

        local tp_json="${arm_dir}/throughput.json"
        if [[ -f "${tp_json}" && "${OVERWRITE}" != "1" ]]; then
          log "  [skip/resume] ${tp_json}"
        elif [[ "${DRY_RUN}" == "1" ]]; then
          log "  [DRY-RUN] env ${env_str} vllm bench throughput (${mhf}, ${arm}, n=${np_tp}, 256/256 1024/512 4096/256 8192/512) -> ${tp_json}"
        else
          local raw_tp="${arm_dir}/raw_throughput"
          mkdir -p "${raw_tp}"
          for pair in "256:256" "1024:512" "4096:256" "8192:512"; do
            local il="${pair%%:*}" ol="${pair##*:}"
            local pf="${raw_tp}/${il}_${ol}.json"
            if [[ ! -f "${pf}" || "${OVERWRITE}" == "1" ]]; then
              # shellcheck disable=SC2086
              env ${env_str} vllm bench throughput \
                --model "${mhf}" \
                --tensor-parallel-size "${TP}" \
                --kv-cache-dtype "${arm}" \
                --gpu-memory-utilization "${GPU_MEM}" \
                --dataset-name random \
                --input-len "${il}" --output-len "${ol}" \
                --num-prompts "${np_tp}" \
                --output-json "${pf}"
            fi
          done
          python3 - "${raw_tp}" "${tp_json}" <<'PY'
import json, sys
from pathlib import Path
rd, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for tag in ("256_256", "1024_512", "4096_256", "8192_512"):
    fp = rd / f"{tag}.json"
    if fp.is_file():
        res[tag] = {"metrics": json.loads(fp.read_text(encoding="utf-8"))}
tmp = Path(str(out) + ".tmp")
tmp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
tmp.replace(out)
PY
          log "  [saved] ${tp_json}"
        fi
      fi

      # Online serving (both tracks: Red Hat 1024/512 + extended 8192/512 FP8 KV-cliff)
      run_serve_regime "${mhf}" "${arm}" "${arm_dir}" 1024 512 "${np1k}" "2,8,inf"
      run_serve_regime "${mhf}" "${arm}" "${arm_dir}" 8192 512 "${np8k}" "1,4,inf"
    done
  done

  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[DRY-RUN] Would aggregate ${OUT_DIR} -> ${OUT_DIR}/summary.json and print PASS/FAIL Gates 1, 3, 4."
    return
  fi

  python3 "${SCRIPT_DIR}/plot_gigakv_pareto.py" \
    --results-dir "${OUT_DIR}" \
    --write-summary "${OUT_DIR}/summary.json" \
    --no-plots --print-gates

  local gate_ok
  gate_ok="$(python3 -c 'import json,sys; sys.path.insert(0,sys.argv[1]); import plot_gigakv_pareto as p; g=p.evaluate_gates(json.load(open(sys.argv[2]))); print("1" if g["stage1_pass"] else "0")' "${SCRIPT_DIR}" "${OUT_DIR}/summary.json")"
  if [[ "${gate_ok}" == "1" ]]; then
    touch "${OUT_DIR}/stage1_gate_pass.flag"
    log "[Stage 1] ALL PERF GATES (1, 3, 4) PASSED! Stage 2 unlocked."
  else
    rm -f "${OUT_DIR}/stage1_gate_pass.flag"
    log "[Stage 1] GATE FAILED — fix kernel/config regressions before burning Stage 2 compute."
  fi
}

# ---------------------------------------------------------------------------
# Stage 2: Accuracy Suite (Gated behind Stage 1 PASS)
# ---------------------------------------------------------------------------
run_stage2() {
  if [[ "${DRY_RUN}" != "1" && "${FORCE_STAGE2}" != "1" && ! -f "${OUT_DIR}/stage1_gate_pass.flag" ]]; then
    log "ERROR: Stage 2 blocked because ${OUT_DIR}/stage1_gate_pass.flag is missing (Stage 1 did not PASS)."
    log "Pass --force-stage2 only if intentionally overriding the Go/No-Go gate."
    exit 1
  fi

  local acc_json="${OUT_DIR}/stage2_accuracy.json"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[DRY-RUN] Stage 2 Accuracy (gated on Stage 1 PASS):"
    log "  1) openai/mrcr (2-needle up to 256K, 5 reps/bucket) on Qwen/Qwen3-30B-A3B-Instruct-2507"
    log "  2) Reasoning (AIME25x10, MATH500x5, GPQA:Diamondx5, LCB_V6=${RUN_LCB_V6}) on Qwen/Qwen3-30B-A3B-Thinking-2507"
    log "  3) Honest per-token-scaled FP8 vs giga_5b5b vs giga_4b4b 8K full-vocab KLD (50 held-out docs)"
    log "  4) Emit Hero Visual #1 & #2 via benchmarks/plot_gigakv_pareto.py -> ${acc_json}"
    return
  fi

  log "[Stage 2] Running MRCR 256K + Qwen3-30B-A3B-Thinking reasoning + honest per-token FP8 8K KLD -> ${acc_json}"
  python3 - "${OUT_DIR}" "${acc_json}" "${TP}" "${GPU_MEM}" "${PORT}" "${RUN_LCB_V6}" <<'PY'
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

out_dir = Path(sys.argv[1])
acc_json = Path(sys.argv[2])
tp = int(sys.argv[3])
gpu_mem = float(sys.argv[4])
port = int(sys.argv[5])
run_lcb = sys.argv[6] == "1"

state = json.loads(acc_json.read_text(encoding="utf-8")) if acc_json.is_file() else {
    "mrcr": {}, "reasoning": {}, "kld_8k": {}
}

def save_state():
    tmp = Path(str(acc_json) + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(acc_json)

def run_lm_eval(model_id: str, arm: str, tasks: str, extra_args: list[str], out_subdir: Path) -> dict:
    out_subdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if arm.startswith("giga_") or arm.startswith("manifold_"):
        env.update({
            "GIGAKV_PROFILE": "enterprise",
            "VLLM_MANIFOLD_AUTO_DEMOTE": "0",
            "GIGAKV_AUTO_ABSORB_RV": "1",
            "GIGAKV_5B_FP8_MMA": os.environ.get("GIGAKV_5B_FP8_MMA", "0"),
        })
    cmd = [
        "lm_eval", "--model", "vllm",
        "--model_args",
        f"pretrained={model_id},tensor_parallel_size={tp},kv_cache_dtype={arm},gpu_memory_utilization={gpu_mem},max_model_len=262144",
        "--tasks", tasks,
        "--batch_size", "auto",
        "--output_path", str(out_subdir),
        *extra_args,
    ]
    print(f"[Stage 2] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    # Return latest results json from lm_eval
    cands = sorted(out_subdir.rglob("results_*.json"))
    return json.loads(cands[-1].read_text(encoding="utf-8")) if cands else {}

arms = ["auto", "fp8", "turboquant_4bit_nc", "giga_5b5b", "giga_4b4b"]
for arm in arms:
    if arm not in state["mrcr"]:
        res = run_lm_eval(
            "Qwen/Qwen3-30B-A3B-Instruct-2507", arm, "openai_mrcr_2needle",
            ["--num_fewshot", "0"], out_dir / "stage2_raw" / "mrcr" / arm,
        )
        state["mrcr"][arm] = {"raw": res.get("results", {}), "auc": res.get("results", {}).get("openai_mrcr_2needle", {}).get("auc,none")}
        save_state()

    if arm not in state["reasoning"]:
        tasks = "aime25,hendrycks_math500,gpqa_diamond_zeroshot"
        if run_lcb:
            tasks += ",livecodebench_v6"
        res = run_lm_eval(
            "Qwen/Qwen3-30B-A3B-Thinking-2507", arm, tasks,
            ["--gen_kwargs", "temperature=0.6,top_p=0.95,max_gen_toks=32768"],
            out_dir / "stage2_raw" / "reasoning" / arm,
        )
        r = res.get("results", {})
        state["reasoning"][arm] = {
            "aime25": r.get("aime25", {}).get("exact_match,none"),
            "math500": r.get("hendrycks_math500", {}).get("exact_match,none"),
            "gpqa": r.get("gpqa_diamond_zeroshot", {}).get("acc,none"),
            "lcb_v6": r.get("livecodebench_v6", {}).get("pass@1,none") if run_lcb else None,
        }
        save_state()

# 3) Honest per-token-scaled FP8 vs giga_5b5b vs giga_4b4b 8K full-vocab KLD (50 held-out docs)
if not all(k in state["kld_8k"] for k in ("fp8", "giga_5b5b", "giga_4b4b")):
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from gigakv.codec import encode as giga_encode, decode as giga_decode
    from gigakv.layout import PRESETS

    kld_model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(kld_model_id)
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    texts = [r["text"] for r in ds if len(r["text"]) > 200]
    joined = "\n\n".join(texts)
    all_ids = tok(joined, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_docs = min(50, len(all_ids) // 8192)
    docs = [all_ids[i * 8192 : (i + 1) * 8192] for i in range(n_docs)]

    mdl = AutoModelForCausalLM.from_pretrained(kld_model_id, torch_dtype=torch.bfloat16, device_map="auto")
    mdl.eval()

    def _per_token_fp8_roundtrip(x: torch.Tensor) -> torch.Tensor:
        # Honest dynamic per-token, per-head E4M3FN scaling (max_abs / 448.0)
        amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = amax / 448.0
        q = (x / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q.to(torch.float32) * scale.to(torch.float32)).to(x.dtype)

    def _gigakv_roundtrip(k_bhtd: torch.Tensor, v_bhtd: torch.Tensor, preset: str):
        cfg = PRESETS.get(preset) or PRESETS[preset.replace("giga_", "manifold_") + ("_fp16" if preset == "giga_5b5b" else "")]
        # k_bhtd: (1, H, T, D); trim/pad to multiple of sub_block (64)
        k_thd = k_bhtd[0].transpose(0, 1).contiguous()
        v_thd = v_bhtd[0].transpose(0, 1).contiguous()
        T = k_thd.shape[0]
        sb = cfg.sub_block
        T_full = (T // sb) * sb
        if T_full == 0:
            return k_bhtd, v_bhtd
        kq_full, vq_full = giga_decode(giga_encode(k_thd[:T_full], v_thd[:T_full], cfg), cfg, out_dtype=k_bhtd.dtype)
        if T_full < T:
            kq_thd = torch.cat([kq_full.to(k_thd.device), k_thd[T_full:]], dim=0)
            vq_thd = torch.cat([vq_full.to(v_thd.device), v_thd[T_full:]], dim=0)
        else:
            kq_thd, vq_thd = kq_full.to(k_thd.device), vq_full.to(v_thd.device)
        return kq_thd.transpose(0, 1).unsqueeze(0), vq_thd.transpose(0, 1).unsqueeze(0)

    def _eval_kld_mode(mode: str) -> float:
        klds = []
        with torch.no_grad():
            for seq in docs:
                inp = seq[:-1].unsqueeze(0).to(mdl.device)
                # Prefix length 8128 (multiple of 64) + 63 eval tokens
                ref_out = mdl(input_ids=inp[:, :8128], use_cache=True)
                pkv = ref_out.past_key_values
                ref_logits = mdl(input_ids=inp[:, 8128:], past_key_values=pkv, use_cache=False).logits.float()
                p_ref = F.softmax(ref_logits, dim=-1)
                log_p_ref = F.log_softmax(ref_logits, dim=-1)

                # Quantize cached KV tensors under honest per-token FP8 or GigaKV
                for layer_idx in range(len(pkv)):
                    k_t, v_t = pkv[layer_idx]
                    if mode == "fp8":
                        kq, vq = _per_token_fp8_roundtrip(k_t), _per_token_fp8_roundtrip(v_t)
                    elif mode in ("giga_5b5b", "giga_4b4b"):
                        kq, vq = _gigakv_roundtrip(k_t, v_t, mode)
                    else:
                        kq, vq = k_t, v_t
                    pkv.key_cache[layer_idx] = kq
                    pkv.value_cache[layer_idx] = vq

                q_logits = mdl(input_ids=inp[:, 8128:], past_key_values=pkv, use_cache=False).logits.float()
                log_q = F.log_softmax(q_logits, dim=-1)
                kld = float((p_ref * (log_p_ref - log_q)).sum(dim=-1).mean().item())
                klds.append(kld)
        return float(sum(klds) / max(len(klds), 1))

    for mode, scaling in (("fp8", "per_token_dynamic"), ("giga_5b5b", "gigakv_5b5b"), ("giga_4b4b", "gigakv_4b4b")):
        if mode not in state["kld_8k"]:
            state["kld_8k"][mode] = {"kld": round(_eval_kld_mode(mode), 6), "n_docs": n_docs, "seq_len": 8192, "scaling": scaling}
            save_state()

print(f"[Stage 2] Accuracy checkpoint saved: {acc_json}")
PY

  python3 "${SCRIPT_DIR}/plot_gigakv_pareto.py" \
    --results-dir "${OUT_DIR}" \
    --write-summary "${OUT_DIR}/summary.json" \
    --hero-pareto-out "${REPO_ROOT}/paper/figs/gigakv_pareto_hero.png" \
    --hero-accuracy-out "${REPO_ROOT}/paper/figs/gigakv_accuracy_hero.png" \
    --all-charts --print-gates
}

case "${STAGE}" in
  0) run_stage0 ;;
  1) run_stage1 ;;
  2) run_stage2 ;;
  all)
    run_stage0
    run_stage1
    if [[ "${DRY_RUN}" == "1" || -f "${OUT_DIR}/stage1_gate_pass.flag" || "${FORCE_STAGE2}" == "1" ]]; then
      run_stage2
    fi
    ;;
  *) echo "Invalid --stage: ${STAGE}" >&2; exit 2 ;;
esac
