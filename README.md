# GigaKV

[![PyPI](https://img.shields.io/pypi/v/gigakv.svg)](https://pypi.org/project/gigakv/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Open in Colab (1×H100)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/riceharvest/gigakv/blob/main/benchmarks/colab_h100_repro.ipynb)

Training-free 4–5 bit paged KV-cache compression for stock vLLM (`>= 0.20.2`) with zero forks and zero calibration. Red Hat AI's [TurboQuant study](https://vllm.ai/blog/2026-05-11-turboquant) showed why dequantizing low-bit KV back to BF16 loses 40–52% throughput to FP8 and degrades hard reasoning; GigaKV addresses both causes via rotated gated-FP16 sub-block DC centering, DP-optimal FP8-E4M3 codebooks, guarded value-rotation absorption, and L1-LUT split-K decode with FULL CUDA graphs.

<p align="center">
  <img src="paper/figs/fig2_v2_pareto.png" alt="GigaKV 8K forward-KL vs KV-cache compression Pareto across 6 models" width="100%">
</p>

<sub>Offline 8K forward-KL Pareto across 6 models (<code>n=30</code> held-out docs/model; legend shows former working name <code>ManifoldKV</code>). <code>giga_5b5b</code> beats per-token scaled FP8 on 5/6 models at <code>2.98×</code> compression, and <code>giga_4b4b</code> beats OCP MXFP4 and Blackwell NVFP4 on 180/180 docs at <code>3.66×</code>.</sub>

## Quickstart (Stock vLLM, Zero Fork)

```bash
pip install "gigakv[vllm]"
GIGAKV_PROFILE=enterprise vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_5b5b
```

Or launch via the thin CLI wrapper (`giga_5b5b` default; pass `--kv-cache-dtype giga_4b4b` for higher density):

```bash
gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --profile enterprise
```

`GIGAKV_PROFILE=enterprise` / `--profile enterprise` keeps FULL CUDA graphs enabled (disabling dynamic auto-demotion) and activates guarded `R_v` weight absorption on unquantized BF16/FP16 linear layers, falling back cleanly to online `R_v` rotation on quantized weights (FP8/INT8/AWQ/GPTQ).

## Hero Presets (`D=128`, vs `512 B/h/t` BF16 / `256 B/h/t` FP8)

| `--kv-cache-dtype` | Format | Wire Bytes | vs BF16 | vs FP8 | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `giga_5b5b` | 5b K / 5b V | `172.0 B` | `2.98×` | `1.49×` | **Default** — quality-first (beats scaled FP8 KL on 5/6 models, near-BF16) |
| `giga_4b4b` | 4b K / 4b V | `140.0 B` | `3.66×` | `1.83×` | High density & throughput (DP-E4M3 FP8-MMA tile) |

`giga_2b2b` (`76.0 B/h/t`, `6.74×` vs BF16) is also included for extreme-density workloads where a small accuracy margin is acceptable. Backward compatibility: `manifold_*` dtype aliases (`manifold_4b4b`, `manifold_5b5b_fp16`, `manifold_2b2b`) and the `manifold_kv` Python import shim remain 1:1 compatible (renamed from ManifoldKV to avoid collision with `arXiv:2602.08343`).

## Verified Results & H100 Reproduction

- **Accuracy:** On 13-task RULER 32K (`Qwen3-4B`), `giga_4b4b` matches BF16 identically (`84.74%` vs `84.74%`). On 8-task LongBench, both `giga_4b4b` and `giga_5b5b` pass formal $\pm 2.0$-pt TOST equivalence vs BF16 ($p_{\text{TOST}} \le 2.6 \times 10^{-7}$). In live vLLM, `giga_5b5b` achieves `4.5×–6.4×` lower KL than stock `--kv-cache-dtype fp8` on `Llama-3.1-8B` / `Qwen3-4B` and eliminates `Qwen2.5` `+316` bias collapse.
- **Live vLLM Serving:** Quantizes **100% of layers** (keeping only positions `0..3` per sequence as exact BF16 sinks) and beats BF16 FlashAttention-2 across matched serving batches (`4b4b` `+12%–22%`, `5b5b` `+5%–10%` on RTX 3060 W8A16, up to `1.64×` peak throughput vs BF16).
- **H100 Red Hat Mirror (`Qwen3-30B-A3B` & `Qwen3-32B`, `v0.20.2` + `v0.35+`):** Run the resumable [Colab 1×H100 notebook](https://colab.research.google.com/github/riceharvest/gigakv/blob/main/benchmarks/colab_h100_repro.ipynb) or pinned Docker targets (`:vllm-0.20.2` and `:vllm-latest`), then plot zero-origin Pareto charts directly from raw JSONs with [benchmarks/plot_gigakv_pareto.py](benchmarks/plot_gigakv_pareto.py):

```bash
docker build --target vllm-0.20.2 -t gigakv:vllm-0.20.2 .
docker run --gpus all --ipc=host --rm --entrypoint bash gigakv:vllm-0.20.2 /opt/gigakv/benchmarks/repro_redhat.sh
```

## When to Stick With BF16 or FP8

- **BF16:** Short contexts or low concurrency where VRAM is not constrained (zero quantization risk).
- **Stock FP8:** Workloads where `2×` KV capacity already meets SLA with no extra dependencies.
- **Hardware / Weight Caveats:** FP8-MMA register-tile acceleration for `giga_4b4b` requires `sm >= 89` (Ada, Hopper, Blackwell); pre-Ada GPUs get capacity and bandwidth wins without FP8-MMA. Quantized-weight checkpoints (FP8/INT8/AWQ/GPTQ) automatically fall back to online `R_v` rotation.

## Documentation & Verification

- **Codec Design, Lean 4 Algebraic Proofs & Ablation Archive:** [docs/METHODS_AND_PROOFS.md](docs/METHODS_AND_PROOFS.md)
- **Upstream Engine Integration Status (Plugin, Merged `xe-serve`, Open RFCs/PRs):** [docs/UPSTREAM_STATUS.md](docs/UPSTREAM_STATUS.md)
- **Tests:** `pytest -q tests/test_gigakv_micro.py` (micro-scale unit, math & parity suite)

## License & Citation

Apache-2.0 ([LICENSE](LICENSE)).

```bibtex
@misc{albers2027gigakv,
  title  = {GigaKV: Training-Free 4--5 Bit Paged KV-Cache Compression for Stock vLLM},
  author = {Dario Albers},
  year   = {2027},
  url    = {https://github.com/riceharvest/gigakv}
}
```
