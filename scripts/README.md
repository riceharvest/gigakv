# ManifoldKV Reproduction & Benchmark Scripts

All scripts resolve repository paths relative to `REPO_ROOT = Path(__file__).resolve().parent.parent` (`results/`, `paper/figs/`), default to public HuggingFace model IDs, and auto-detect accelerators (`--device auto`: `cuda` -> `xpu` -> `cpu`).

## Common Environment Overrides

| Variable | Purpose |
| :--- | :--- |
| `MANIFOLD_DATA_DIR` | Root directory for optional local evaluation corpora (`wiki.test.raw`, `math500.jsonl`, `longbench_data/data/`). |
| `MANIFOLD_WIKI_PATH` | Direct path to raw WikiText-2 test corpus (`wiki.test.raw`); overrides `MANIFOLD_DATA_DIR`. |
| `MANIFOLD_MATH500_PATH` | Direct path to `math500.jsonl` for `eval_vllm_v2_downstream_b70.py`. |
| `MANIFOLD_LONGBENCH_DIR` | Directory containing LongBench `<task>.jsonl` files. |
| `MANIFOLD_VLLM_REPO` | Local checkout of the in-tree vLLM PR (`vllm-project/vllm#72859`) for in-tree kernel microbenchmarks. |
| `MANIFOLD_LLAMACPP_REPO` | Local checkout of `llama.cpp` (`ggml-org/llama.cpp#34119`) for `bench_llamacpp_kld_matched.py`. |
| `XE_SERVE_REPO` | Local checkout of `xe-serve` (`SergiioB/xe-serve#99`) for Qwen4-35B-A3B benchmarks. |
| `SEALKV_ROOT` | Local checkout of `Dao-AILab/sealkv-kv-quant-inference` for SealKV head-to-head scripts. |
| `INKLING_MODEL_DIR` | Optional local snapshot path for `thinkingmachines/Inkling-2-Mini`. |

---

## Script Index

### 1. Offline Rate–Distortion, Lattice Shootouts & Ablations
- `eval_round8_skvq_and_abl.py` — 6-model wire-format SKVQ + ablation suite (`--device auto`, `--results-dir`).
- `eval_round6_unified.py` / `eval_round7_fair_baselines.py` / `eval_round5_unified.py` — Unified bit-exact wire-format KL / dCE / paired Holm evaluations (`--model`, `--kind`, `--pack`, `--out`, `--device auto`).
- `eval_phase2_shootout.py` — v3 lattice (`S4D-2b`, `E8`) vs scalar / `TurboQuant` / `FP8` shootout (`--model`, `--device auto`).
- `eval_sealkv_h2h.py` & `eval_phase5_sealkv_head2head.py` — Head-to-head comparison against official `SealKV` (`--sealkv-root` / `--sealkv-repo`, `--device auto`).
- `eval_dense_paper.py`, `eval_lfm3_paper.py`, `eval_modern_hybrids.py`, `eval_qwen38_27b.py`, `eval_inkling_paper.py`, `eval_quant_weights_kv.py` — Per-architecture paper evaluations (`--device auto`, `--pack`, `--out`).
- `eval_unified_table1.py` & `eval_review_ablations.py` — Table 1 and reviewer ablation harnesses (`--device auto`).

### 2. Production vLLM Serving, RULER, Downstream & v4/v5 Agent Benchmarks
- `bench_vllm_cuda_qwen3_4b_rtx3060.py` / `bench_vllm_cuda_rtx3060.py` — End-to-end CUDA vLLM v1 serving throughput & KV capacity (`--model`, `--gpu-mem`, `--max-num-seqs`, `--out`).
- `bench_vllm_v7_fullvocab_kl_b70.py` — Production vLLM full-vocabulary forward KL + KV capacity (`--model`, `--wiki`, `--device auto`).
- `bench_r8_b70_512tok_table8.py` & `bench_vllm_batched_b70_r6.py` — Executed simultaneous multi-request 128K/256K batched serving (`--device auto`, `--out`).
- `eval_ruler13_vllm_r8.py` — Full 13-task official RULER 32K evaluation in vLLM (`--model`, `--kv-dtype`, `--ctx-len 32768`, `--out`).
- `eval_ruler_vllm_r6.py` / `eval_ruler_vllm_r7.py` — 3-task and 6-task chat-templated RULER evaluations.
- `eval_vllm_v2_downstream_b70.py` — MATH-500 & 8-task LongBench evaluation in vLLM (`--model`, `--kv-dtype`, `--math --math-file ...`, `--longbench --longbench-dir ...`, `--out`).
- `test_r8_bp_tail_b256.py` — `B=256` BlockPool-backed tail & preemption stress test (`--model`, `--kv-dtype`, `--stress`).
- `verify_vllm_mtp_k1_k2.py` — Greedy MTP speculative decoding parity check (`--model`, `--wiki`, `--device auto`).
- `bench_agent_100turn_v4.py` — 100-turn parallel-agent ManifoldKV v4/v5 benchmark (`--model` or `--synthetic-tiny`, `--device auto`).

### 3. Kernel Microbenchmarks & Cross-Engine Verification
- `run_triton_parity.py` — Pure-PyTorch vs Triton wire-format parity (`--preset`, `--device auto`).
- `run_bf16_parity.py` — Same-document FP16 vs BF16 parity check (`--model`, `--pack`, `--device auto`).
- `bench_phase3_hopper_fp8mma.py` — `sm_89+` / `sm_90` / `sm_120` FP8-MMA high-batch decode roofline (`--batches`, `--seq-lens`, `--out`).
- `bench_e2e_step_vs_fa2_cg_r7.py`, `bench_e2e_step_vs_fa2_cuda.py`, `bench_in_tree_e2e_cuda.py`, `bench_in_tree_v2_vs_fa2_cuda.py`, `bench_v2_flashinfer_cuda.py` — In-tree CUDA-graph / Triton decode microbenchmarks vs FlashAttention-2 (`--vllm-repo`, `--out`).
- `verify_engine_prs_gpu.py` — GPU parity & speedup verification across vLLM & SGLang PRs (`--vllm-tm`, `--sglang-dir`, `--out`).
- `bench_llamacpp_kld_matched.py` — Matched-backend `llama.cpp` WikiText-2 PPL + KLD (`--model <file.gguf>`, `--corpus`, `--bin`).
- `eval_xe_serve_qwen4_pareto.py`, `bench_xe_serve_qwen4_speed.py`, `bench_xe_serve_qwen4_batch.py` — `xe-serve` Qwen4-35B-A3B quality, depth scaling, and multi-slot batch benchmarks (`--xe-bin`, `--kernels`, `--model`, `--wiki`).

### 4. Tables, Publication Figures & Audit
- `build_numbers.py` & `compute_table3_stats.py` — Compile `results/verified_numbers.json` and Table 3 paired Holm / TOST statistics.
- `gen_tables.py` — Generate LaTeX paper tables from `results/verified_numbers.json`.
- `make_figures.py`, `make_figures_v2.py`, `make_v3_paper_figures.py` — Regenerate `paper/figs/fig1..fig8` directly from `results/*.json`.
- `plot_pareto_256k_b70.py` & `plot_xe_serve_qwen4_pareto.py` — Standalone 256K Pareto & `xe-serve` plots.
- `self_audit.py` — Automated pre-audit verification suite over `results/` and `paper/`.

---

## Quick Examples

```bash
# Pure-PyTorch / Triton wire-format parity (CPU or GPU)
python scripts/run_triton_parity.py --preset manifold_4b_s4d2b

# 100-turn parallel-agent v4 benchmark (synthetic fast smoke test)
python scripts/bench_agent_100turn_v4.py --synthetic-tiny --num-turns 20

# Full 13-task RULER 32K in vLLM
python scripts/eval_ruler13_vllm_r8.py \
  --model Qwen/Qwen3-4B-Instruct-2507 \
  --kv-dtype manifold_4b4b --ctx-len 32768 --out results/ruler13_4b4b.json

# End-to-end CUDA vLLM serving benchmark
python scripts/bench_vllm_cuda_qwen3_4b_rtx3060.py \
  --model Qwen/Qwen3-4B-Instruct-2507 --gpu-mem 0.85 --max-num-seqs 16

# Regenerate all paper figures from committed results/*.json
python scripts/make_figures_v2.py && python scripts/make_v3_paper_figures.py
```
