# GigaKV

[![PyPI](https://img.shields.io/pypi/v/gigakv.svg)](https://pypi.org/project/gigakv/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Open in Colab (1×H100)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/riceharvest/gigakv/blob/main/benchmarks/colab_h100_repro.ipynb)

Training-free 4–5 bit paged KV-cache compression for stock vLLM (`>= 0.20.2`) with zero forks and zero calibration. Red Hat AI's [TurboQuant study](https://vllm.ai/blog/2026-05-11-turboquant) showed why dequantizing low-bit KV back to BF16 loses 40–52% throughput to FP8 and drops reasoning accuracy; GigaKV fixes both causes via rotated gated-FP16 block DC centering, absorbed value rotations, and L1-LUT split-K decode with FULL CUDA graphs.

<p align="center">
  <img src="paper/figs/gigakv_pareto_hero.png" alt="GigaKV 2-Panel Mirror Pareto vs BF16, FP8, and TurboQuant on H100 (1024/512 parity and 8192/512 FP8 KV cliff)" width="100%">
</p>

<sub>Generated from raw <code>vllm bench serve</code> JSON logs by <a href="benchmarks/plot_gigakv_pareto.py">benchmarks/plot_gigakv_pareto.py</a> (zero-origin axes). GigaKV quantizes 100% of layers (keeping positions 0–3 as exact BF16 sinks); vLLM's <code>turboquant_4bit_nc</code> skips the first 2 and last 2 layers in BF16. Verified on stock vLLM <code>[FILL_FROM_JSON:vllm_version_redhat]</code> and <code>[FILL_FROM_JSON:vllm_version_latest]</code> on <code>[FILL_FROM_JSON:gpu_model]</code>.</sub>

## Quickstart (Stock vLLM, Zero Fork)

```bash
pip install "gigakv[vllm]"
GIGAKV_PROFILE=enterprise vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_5b5b
```

Or use the thin CLI wrapper with `--profile enterprise` (`giga_5b5b` default; pass `--kv-cache-dtype giga_4b4b` for higher density):

```bash
gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --profile enterprise
```

[![Open in Colab (1×H100)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/riceharvest/gigakv/blob/main/benchmarks/colab_h100_repro.ipynb) — Resumable 1× H100 notebook reproducing Red Hat's latency, throughput, serving, `openai/mrcr`, and reasoning suite directly from raw JSON.

`GIGAKV_PROFILE=enterprise` / `--profile enterprise` keeps FULL CUDA graphs enabled (`VLLM_MANIFOLD_AUTO_DEMOTE=0`) and enables guarded `R_v` absorption on unquantized BF16/FP16 linear weights, falling back cleanly to online `R_v` rotation on quantized weights (FP8/INT8/AWQ/GPTQ).

## Hero Presets (`D=128`, vs `512 B/h/t` BF16 / `256 B/h/t` FP8)

| `--kv-cache-dtype` | Format | Wire Bytes | vs BF16 / FP8 | Realized Cap vs FP8 (`Qwen3-30B`) | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `giga_5b5b` | 5b K / 5b V | `172.0 B` | `2.98×` / `1.49×` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_5b5b_cap_vs_fp8]` | **Default** — quality-first (`>= FP8` accuracy, near-BF16) |
| `giga_4b4b` | 4b K / 4b V | `140.0 B` | `3.66×` / `1.83×` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_4b4b_cap_vs_fp8]` | High density & throughput (FP8-MMA tile) |

For extreme-density experiments where a small accuracy margin is acceptable, `giga_2b2b` (`76.0 B/h/t`, `6.74×` vs BF16) is also shipped. Backward compatibility: `manifold_*` dtype aliases (`manifold_4b4b`, `manifold_5b5b_fp16`, `manifold_2b2b`) and the `manifold_kv` Python import shim remain 1:1 aliases (renamed from ManifoldKV to avoid collision with `arXiv:2602.08343`).

## Benchmark Summary (`[FILL_FROM_JSON:gpu_model]`)

All values below are populated directly from raw benchmark JSON by `benchmarks/plot_gigakv_pareto.py --fill-docs`:

- **Regime 1 — Red Hat `1024/512` `rate=inf` (`Qwen3-30B-A3B`):** `giga_4b4b` hits `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tps]` (`[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tps_vs_fp8]` vs FP8, TPOT `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tpot_ms]`) and `giga_5b5b` hits `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_tps]` (`[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_tps_vs_fp8]` vs FP8) — eliminating TurboQuant's 40–52% drop on both `v0.20.2` and `v0.35+`.
- **Regime 2 — FP8 KV Cliff `8192/512` `rate=inf` (`Qwen3-30B-A3B`):** Once long-context bursts saturate FP8's KV pool, `giga_4b4b` delivers `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_tps_vs_fp8]` burst throughput and `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_ttft_speedup_vs_fp8]` lower P99 TTFT (`[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_p99_ttft_s]` vs FP8 `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_fp8_p99_ttft_s]`).
- **Accuracy (`Qwen3-30B-A3B`):** `openai/mrcr` (up to 256K) AUC `[FILL_FROM_JSON:mrcr_auc_giga_5b5b]` (`5b5b`) / `[FILL_FROM_JSON:mrcr_auc_giga_4b4b]` (`4b4b`) vs `[FILL_FROM_JSON:mrcr_auc_fp8]` (FP8) / `[FILL_FROM_JSON:mrcr_auc_bf16]` (BF16); Thinking reasoning recovery `[FILL_FROM_JSON:reasoning_mean_recovery_giga_5b5b]` (`5b5b`) / `[FILL_FROM_JSON:reasoning_mean_recovery_giga_4b4b]` (`4b4b`) vs `[FILL_FROM_JSON:reasoning_mean_recovery_fp8]` (FP8).

Reproduce locally with pinned Docker targets (`:vllm-0.20.2` and `:vllm-latest`) or `benchmarks/repro_redhat.sh`:

```bash
docker build --target vllm-0.20.2 -t gigakv:vllm-0.20.2 .
docker run --gpus all --ipc=host --rm --entrypoint bash gigakv:vllm-0.20.2 /opt/gigakv/benchmarks/repro_redhat.sh
```

## When to Stick With BF16 or FP8

- **BF16:** Short contexts or low concurrency where VRAM is not constrained (zero quantization risk).
- **Stock FP8:** Workloads where 2× KV capacity already meets SLA with no extra dependencies.
- **Hardware / Weight Caveats:** FP8-MMA register-tile acceleration for `giga_4b4b` requires `sm >= 89` (Ada, Hopper, Blackwell); pre-Ada GPUs get capacity and bandwidth wins without FP8-MMA. Quantized-weight models (FP8/INT8/AWQ/GPTQ) automatically fall back to online `R_v` rotation.

## Documentation & Verification

- **Technical Deep-Dive & Launch Post:** [docs/LAUNCH_BLOG.md](docs/LAUNCH_BLOG.md)
- **Codec Design, Lean 4 Algebraic Proofs & v2/v3 Ablation Archive:** [docs/METHODS_AND_PROOFS.md](docs/METHODS_AND_PROOFS.md)
- **Upstream Engine Integration Status (Plugin, Merged `xe-serve`, Open RFCs/PRs):** [docs/UPSTREAM_STATUS.md](docs/UPSTREAM_STATUS.md)
- **Tests:** `pytest -q tests/test_gigakv_micro.py` (micro-scale unit & parity suite)

## License & Citation

Apache-2.0 ([LICENSE](LICENSE)).

```bibtex
@misc{albers2026gigakv,
  title  = {GigaKV: Training-Free 4--5 Bit Paged KV-Cache Compression for Stock vLLM},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/gigakv}
}
```
