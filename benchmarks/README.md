# GigaKV Benchmarks & Red Hat Mirror Repro Harness

Reproducible `$0`-extra-cash Colab `1x H100 80GB`, cloud/Docker H100 (`TP=1/2/4`), and zero-origin figure generation harness directly mirroring Red Hat AI's vLLM TurboQuant study (`vllm.ai/blog/2026-05-11-turboquant`).

## Files

- `colab_h100_repro.ipynb` — 3-stage resumable Google Colab `1x H100 80GB` notebook with Google Drive per-arm JSON checkpointing, `sm_90` assertion, CUDA-graph verification, `R_v` absorption parity (`max |diff| < 1e-3`), `5b5b` FP8-MMA vs FP16-MMA ablation, automatic Stage 1 PASS/FAIL gating, and an explicit non-publishable `L4_DEBUG_MODE` toggle (`Qwen3-8B`).
- `repro_redhat.sh` — Same resumable CLI runner for cloud/Docker H100 (`:vllm-0.20.2` pinned to commit `6ec9bbec3` and `:vllm-latest` for `v0.35+`), auto-scaling to `TP=2`/`TP=4` (`meta-llama/Llama-3.3-70B-Instruct`) when multi-GPU H100 hardware is detected.
- `plot_gigakv_pareto.py` — Zero-origin matplotlib plotter reading ONLY raw benchmark JSONs (never hand-typed numbers) to emit Hero Visual #1 (`paper/figs/gigakv_pareto_hero.png`), Hero Visual #2 (`paper/figs/gigakv_accuracy_hero.png`), and `--fill-docs` / `--check` single-source-of-truth population of `[FILL_FROM_JSON:<key>]` markers in `README.md` and `docs/LAUNCH_BLOG.md`.

## Quick Start

### 1. Google Colab (`1x H100 80GB`, ~40–55 CUs for Stage 1)

Open `benchmarks/colab_h100_repro.ipynb` on a Colab `H100 80GB` runtime and run cells in order:

1. **Cell 0 (Stage 0 Pre-Flight, `sm_89+` FP8-MMA Triton Smoke Test & `5b5b` Ablation, ~30–60 min):** Mounts Google Drive, installs pinned `vLLM v0.20.2` + `vLLM v0.35+` venvs + `gigakv[vllm]>=0.5.4`, asserts `sm_90`, runs real `sm_89+` FP8-MMA Triton compile/execution smoke test for BOTH `giga_4b4b` (`m_act=8` default FP16-MMA + `m_act=32`/`GIGAKV_FP8_MMA=1` FP8-MMA) AND `giga_5b5b` (`GIGAKV_5B_FP8_MMA=0|1`), verifies `Capturing CUDA graphs` ON, logs exact FP8 attention backend (`FA3`/`FlashInfer`) + startup `# GPU blocks` & `Max concurrency`, verifies `absorb_value_rotation_into_model()` (`FP32 max |diff| < 1e-4`, `BF16 rel_L2 < 2e-2` & `KLD < 1e-3`), and locks `GIGAKV_5B_FP8_MMA=0|1`.
2. **Cell 1 (Stage 1 Performance Gate, ~3–4 hr):** Benchmarks unquantized BF16 `Qwen/Qwen3-30B-A3B-Instruct-2507` (`61 GB`, `TP=1`, `gpu_mem=0.92`) and `Qwen/Qwen3-32B` (`64 GB`, `TP=1`, `gpu_mem=0.92`) across `auto`, `fp8`, `turboquant_4bit_nc`, `giga_5b5b`, `giga_4b4b` on `vLLM v0.20.2` plus 4-arm (`auto`, `fp8`, `giga_5b5b`, `giga_4b4b`) `vllm bench serve` on `vLLM v0.35+`. Prints automatic **PASS / FAIL** against Gates 1, 3, and 4.
3. **Cell 2 (Stage 2 Accuracy — gated on Cell 1 PASS):** Runs `openai/mrcr` (up to 256K), `Qwen/Qwen3-30B-A3B-Thinking-2507` (`AIME25x10`, `MATH500x5`, `GPQA:Diamondx5`, `LiveCodeBench-v6x5` ON by default), and honest per-token-scaled FP8 vs `giga_5b5b` vs `giga_4b4b` 8K full-vocab KLD.

### 2. Cloud / Docker H100 CLI (`TP=1`, `TP=2`, or `TP=4`)

```bash
# Red Hat exact track (vLLM v0.20.2, 5 arms)
bash benchmarks/repro_redhat.sh --stage 0 --out-dir results/h100_repro
bash benchmarks/repro_redhat.sh --stage 1 --vllm-tag vllm-0.20.2 --out-dir results/h100_repro

# Latest vLLM v0.35+ track (4 arms, vllm bench serve)
bash benchmarks/repro_redhat.sh --stage 1 --vllm-tag vllm-latest --out-dir results/h100_repro

# Stage 2 accuracy (only after Stage 1 PASS)
bash benchmarks/repro_redhat.sh --stage 2 --out-dir results/h100_repro

# Dry-run without GPU
bash benchmarks/repro_redhat.sh --dry-run --stage all
```

### 3. Plotting & Single-Source-of-Truth Doc Population

```bash
# Generate Hero Visual #1, Hero Visual #2, and gate report from real JSON results
python3 benchmarks/plot_gigakv_pareto.py \
  --results-dir results/h100_repro \
  --write-summary results/h100_repro/summary.json \
  --all-charts --print-gates

# Check that every [FILL_FROM_JSON:<key>] marker in launch docs resolves cleanly
python3 benchmarks/plot_gigakv_pareto.py \
  --summary results/h100_repro/summary.json \
  --no-plots --check --fill-docs docs/LAUNCH_BLOG.md docs/LAUNCH_POSTS.md docs/README_LAUNCH_TEMPLATE.md

# Populate launch docs from the verified summary JSON
python3 benchmarks/plot_gigakv_pareto.py \
  --summary results/h100_repro/summary.json \
  --no-plots --fill-docs docs/LAUNCH_BLOG.md docs/LAUNCH_POSTS.md docs/README_LAUNCH_TEMPLATE.md
```

## Go/No-Go Gate Thresholds

- **Gate 1 (Real KV Capacity, vLLM startup `# GPU blocks`):** `giga_5b5b >= 1.40x` FP8 (`>= 2.80x` BF16) and `giga_4b4b >= 1.72x` FP8 (`>= 3.45x` BF16).
- **Gate 2 (Accuracy):** `giga_5b5b` MRCR AUC `>= FP8` (within `<= 1.0 pt` of BF16), reasoning recovery `>= 99.0%` of BF16 (`>= FP8`), 8K KLD `< per-token FP8`; `giga_4b4b` MRCR within `<= 1.0 pt` of FP8 and reasoning `>= 98.0%` of BF16.
- **Gate 3 (Latency & Offline Throughput):** `latency` (`B=32, 64`) `giga_4b4b <= +5%` vs FP8, `giga_5b5b <= +10%` vs FP8; `throughput` `>= 95%` of FP8 on `256/256`, `1024/512`, `4096/256` and `> 105%` of FP8 on `8192/512`.
- **Gate 4 (Online Serving Pareto, `rate=inf` median of 3 trials):** `1024/512` throughput `>= FP8` and TPOT `<= 1.10x FP8`; `8192/512` `>= 1.30x` burst throughput AND `>= 2.00x` lower P99 TTFT than FP8.

## Non-Publishable Modes

- `L4_DEBUG_MODE` (`--l4-debug` / `L4_DEBUG_MODE = True` in Colab) uses `Qwen/Qwen3-8B` on `1x L4 24GB` strictly for cheap Stage-0 kernel debugging.
- Outputs from `L4_DEBUG_MODE` or `--generate-mock` are stamped `"l4_debug_mode": true` / `"synthetic_mock": true`, watermarked diagonally across every generated chart, and rejected by `--fill-docs` unless `--allow-mock` is explicitly passed for local dry-runs.
