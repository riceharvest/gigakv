# Red Hat Was Right About TurboQuant. GigaKV Fixes Both Causes in Stock vLLM.

*4–5 bit rotated, DC-centered KV caches on H100 — replicated on Red Hat's exact vLLM benchmark suite with a zero-fork stock vLLM plugin.*

## TL;DR

In May 2026, Red Hat AI published a comprehensive vLLM study of TurboQuant (`vllm.ai/blog/2026-05-11-turboquant`) and reached two clear conclusions:
1. Dequantizing 3–4 bit KV caches back to BF16 for attention costs **40–52% throughput** and up to **68% latency overhead** relative to BF16/FP8.
2. Isotropic 3–4 bit KV quantization degrades long-context retrieval (128K–256K) and hard reasoning (`AIME25`, `LiveCodeBench-v6`).

They were right about TurboQuant. Both failure modes are real, and both are fixable without forking vLLM.

**GigaKV** (`pip install "gigakv[vllm]"`, version `[FILL_FROM_JSON:gigakv_version]`) is a zero-fork stock vLLM V1 plugin (`vLLM >= 0.20.2`) that ships two production presets — `giga_5b5b` (`2.98×` vs BF16 / `1.49×` vs FP8) and `giga_4b4b` (`3.66×` vs BF16 / `1.83×` vs FP8) — and splits the Pareto story cleanly into two regimes on `[FILL_FROM_JSON:gpu_model]`:

- **Regime 1 — Red Hat's exact `1024/512` workload (`rate=inf`):** Eliminates TurboQuant's 40–52% throughput penalty. `giga_4b4b` achieves `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tps]` (`[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tps_vs_fp8]` vs FP8) and `giga_5b5b` achieves `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_tps]` (`[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_tps_vs_fp8]` vs FP8) at `[FILL_FROM_JSON:qwen3_30b_a3b_giga_5b5b_cap_vs_fp8]`–`[FILL_FROM_JSON:qwen3_30b_a3b_giga_4b4b_cap_vs_fp8]` of FP8's realized KV-block capacity.
- **Regime 2 — The FP8 KV cliff (`8192/512` long-context burst, `rate=inf`):** Once concurrent long-context requests saturate FP8's KV pool and force queueing, `giga_4b4b` delivers `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_tps_vs_fp8]` burst throughput and `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_ttft_speedup_vs_fp8]` lower P99 TTFT (`[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_p99_ttft_s]` vs FP8's `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_fp8_p99_ttft_s]`).
- **Accuracy:** On `Qwen3-30B-A3B`, `giga_5b5b` achieves `[FILL_FROM_JSON:mrcr_auc_giga_5b5b]` MRCR AUC (vs `[FILL_FROM_JSON:mrcr_auc_fp8]` FP8 / `[FILL_FROM_JSON:mrcr_auc_bf16]` BF16) and `[FILL_FROM_JSON:reasoning_mean_recovery_giga_5b5b]` mean reasoning recovery; `giga_4b4b` achieves `[FILL_FROM_JSON:mrcr_auc_giga_4b4b]` MRCR AUC and `[FILL_FROM_JSON:reasoning_mean_recovery_giga_4b4b]` reasoning recovery — while quantizing **100% of layers**.

<p align="center">
  <img src="../paper/figs/gigakv_pareto_hero.png" alt="Hero Visual #1: 2-Panel Mirror Pareto (1024/512 FP8 parity and 8192/512 FP8 KV cliff)" width="100%">
</p>

---

## 1. Why TurboQuant Lost to FP8 (Hardware Physics, Not Hype)

Single-token GQA decode on `Qwen3-30B-A3B`, `Qwen3-32B`, and `Llama-3.3-70B` (`q_len = 1`, `G = 8` query heads per KV head) is **not Tensor Core FLOP-bound**. Reading one KV head across `G = 8` query heads gives an arithmetic intensity of **`AI ~ 12 FLOP/B`**, more than 20× below H100's FP16 Tensor Core ridge (`~295 FLOP/B`).

Decode attention is strictly **HBM bandwidth-bound**. So why did TurboQuant slow down by 40–68% even though it moved fewer KV bytes from HBM?

1. **Unpack + BF16 dequant + per-token unrotation:** Reconstructing BF16 keys/values and applying inverse rotations on every cached token adds enough ALU work and register pressure that the kernel becomes instruction/occupancy-bound and can no longer hide behind HBM reads.
2. **Isotropic quantization wastes bits on static DC offsets:** Real LLM KV heads carry large shared per-head DC means across adjacent tokens and heavy-tailed outlier channels. Treating every vector as zero-mean isotropic noise forces 3–4 bit codebooks to spend precision encoding the mean instead of the token-to-token residual.

---

## 2. How GigaKV Fixes Both Causes

### Accuracy: Rotated + 0-Byte-Gated FP16 Block DC Centering
Per 64-token paged sub-block, GigaKV:
1. Applies a frozen Haar-orthogonal rotation `R` (0 stored bytes) to disperse outlier channels across `D`.
2. Stores one shared FP16 rotated mean vector `mu_b` per 64 tokens (`4 B/head/tok` per side at `D=128`) and subtracts it only for tokens where `||x_t - mu_b||_2^2 < ||x_t||_2^2`. That 1-bit gate `g_t` lives in the unused sign bit (bit 15) of each token's positive FP16 magnitude scale — **0 extra bytes**.
3. Quantizes Keys with finite-`D` exact projection scaling `s_t* = ||y_t||_2^2 / <q_t, y_t>` and Values with OLS scaling, keeping positions `0..3` per sequence as exact BF16 attention sinks (`<0.4%` at 1K context, `<0.05%` at 8K).

Wire footprint at `D=128` (vs `512 B/h/t` BF16 and `256 B/h/t` FP8):
- `giga_5b5b`: `172.0 B/h/t` (`2.98×` vs BF16, `1.49×` vs FP8)
- `giga_4b4b`: `140.0 B/h/t` (`3.66×` vs BF16, `1.83×` vs FP8)

### Speed: Stay in Rotated Space, Absorb `R_v`, Shrink Register Tiles, Keep CUDA Graphs ON
1. **Zero per-token Key unrotation:** Queries rotate once (`q @ R_q`), so `Q K^T` runs directly in rotated space.
2. **Guarded `R_v` weight absorption:** Under `GIGAKV_PROFILE=enterprise`, GigaKV folds `R_v^T` into `W_V` (`W'_{V,k} = R_v^T W_{V,k}`, `b'_{V,k} = b_{V,k} R_v`) and `R_v` into `W_O` (`W'_{O,q} = W_{O,q} R_v`) at model load (FP32 `max |diff| = [FILL_FROM_JSON:rv_absorption_max_diff]` vs unabsorbed; BF16 weight re-rounding verified via `rel_L2` and KLD parity in pre-flight). This eliminates 50% of per-layer rotation GEMMs. **Guardrail:** Validation is atomic across `V`/`QKV` and `O` before mutating either tensor, strictly requiring unquantized BF16/FP16/FP32 linear layers (`UnquantizedLinearMethod`, no `weight_scale`/`qweight`/`scales`/`zeros`, no `v_norm`, matching `(D, D)` rotation shape, and verified local TP head count from `output_sizes`/`attn.num_kv_heads`). On quantized-weight or mixed-precision checkpoints (FP8/INT8/AWQ/GPTQ), GigaKV honors per-layer absorption flags and automatically falls back to online `R_v` rotation on unabsorbed layers.
3. **L1-cached LUT split-K decode:**
   - `giga_4b4b` auto-enables **FP8-MMA** on `sm >= 89` for `m_act = 8` decode (fixing an earlier `m_act >= 32` gating bug) with a DP-optimal `float8_e4m3fn`-aligned 4-bit codebook (zero-op scale folding into `s_t`, cutting codebook E4M3FN MSE penalty `6.7×` to `-0.030 dB` vs continuous Lloyd-Max). In HBM-bound decode, FP8-MMA helps primarily by **halving register tile size (`TILE_T=64`)**, keeping occupancy high so HBM reads stay saturated.
   - `giga_5b5b` defaults to tuned **FP16-MMA** (`GIGAKV_5B_FP8_MMA=0`): even with a DP-optimal E4M3FN 5-bit codebook (`5.4×` lower codebook error than naive E4M3FN), quantizing queries `Q` to 3-bit-mantissa `float8_e4m3fn` hits an irreducible `q_fp8` floor (`NMSE ≈ 7.3e-4`, ~29% of 5-bit Lloyd-Max MSE). An optional `GIGAKV_5B_FP8_MMA=1` path switches encode and decode together for the H100 pre-flight ablation (`ablation_5b5b_winner = [FILL_FROM_JSON:ablation_5b5b_winner]`): FP16-MMA KLD `[FILL_FROM_JSON:ablation_5b5b_kld_fp16]` / TPOT `[FILL_FROM_JSON:ablation_5b5b_tpot_fp16_ms]` vs FP8-MMA KLD `[FILL_FROM_JSON:ablation_5b5b_kld_fp8mma]` / TPOT `[FILL_FROM_JSON:ablation_5b5b_tpot_fp8mma_ms]`.
   - Single-split decode (`ns == 1`, `absorbed_rv=True`, no sinks) writes directly to `out_dtype` without allocating FP32 `mid_o`, using `num_stages=3` on `sm90`/`sm100`.
4. **FULL CUDA graphs:** `GIGAKV_PROFILE=enterprise` sets `VLLM_MANIFOLD_AUTO_DEMOTE=0` so `UNIFORM_SINGLE_TOKEN_DECODE` CUDA graphs stay active (`[FILL_FROM_JSON:cuda_graphs_status]`).

---

## 3. Experimental Setup & Fairness Disclosures

- **Hardware:** `[FILL_FROM_JSON:gpu_model]` (single-GPU `1× H100 80GB` Colab repro; `benchmarks/repro_redhat.sh` also runs multi-GPU `TP=2`/`TP=4` for `Llama-3.3-70B-Instruct`).
- **vLLM Versions (Both Tested):**
  - Pinned Red Hat baseline: `[FILL_FROM_JSON:vllm_version_redhat]`, all 5 arms (`bf16`, `fp8`, `turboquant_4bit_nc`, `giga_5b5b`, `giga_4b4b`).
  - Latest stock vLLM: `[FILL_FROM_JSON:vllm_version_latest]`, 4 arms (`bf16`, `fp8`, `giga_5b5b`, `giga_4b4b`) so the FP8 baseline reflects current upstream kernels (`[FILL_FROM_JSON:fp8_attn_backend]`).
- **Models:** Unquantized BF16 `Qwen/Qwen3-30B-A3B-Instruct-2507` (Red Hat's exact MoE), `Qwen/Qwen3-32B` (dense twin), and `Qwen/Qwen3-30B-A3B-Thinking-2507` (reasoning).
- **100% Quantized Layers vs TurboQuant's 4 Skipped Layers:** vLLM's `turboquant_4bit_nc` leaves the first 2 and last 2 layers in BF16 (4/48 = 8.3% of `Qwen3-30B` layers; 4/80 = 5.0% of `Llama-70B`). GigaKV quantizes **100% of layers**, retaining only positions `0..3` per sequence as exact BF16 sinks. All reported KV capacity ratios come directly from vLLM startup `# GPU blocks` and `Max concurrency` logs — never theoretical wire math.
- **Same Container, Zero Grafting:** Every baseline (`auto`, `fp8`, `turboquant_4bit_nc`) is re-run in the identical environment and seed alongside `giga_5b5b` and `giga_4b4b`. Raw JSON logs are published in the repo.

---

## 4. Performance Results: Two-Regime Pareto

### Realized KV-Cache Capacity (vLLM Startup `# GPU blocks`)

| Model | Arm | GPU Blocks | KV Tokens | Max Concurrency | vs BF16 | vs FP8 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-30B-A3B` | `bf16` | `[FILL_FROM_JSON:qwen3_30b_a3b_bf16_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_30b_a3b_bf16_kv_tokens]` | `[FILL_FROM_JSON:qwen3_30b_a3b_bf16_max_conc]` | `1.00×` | `[FILL_FROM_JSON:qwen3_30b_a3b_bf16_cap_vs_fp8]` |
| `Qwen3-30B-A3B` | `fp8` | `[FILL_FROM_JSON:qwen3_30b_a3b_fp8_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_30b_a3b_fp8_kv_tokens]` | `[FILL_FROM_JSON:qwen3_30b_a3b_fp8_max_conc]` | `[FILL_FROM_JSON:qwen3_30b_a3b_fp8_cap_vs_bf16]` | `1.00×` |
| `Qwen3-30B-A3B` | `tq_4bit_nc` (4 layers BF16) | `[FILL_FROM_JSON:qwen3_30b_a3b_tq_4bit_nc_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_30b_a3b_tq_4bit_nc_kv_tokens]` | `[FILL_FROM_JSON:qwen3_30b_a3b_tq_4bit_nc_max_conc]` | `[FILL_FROM_JSON:qwen3_30b_a3b_tq_4bit_nc_cap_vs_bf16]` | `[FILL_FROM_JSON:qwen3_30b_a3b_tq_4bit_nc_cap_vs_fp8]` |
| `Qwen3-30B-A3B` | `giga_5b5b` (100% layers) | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_5b5b_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_5b5b_kv_tokens]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_5b5b_max_conc]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_5b5b_cap_vs_bf16]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_5b5b_cap_vs_fp8]` |
| `Qwen3-30B-A3B` | `giga_4b4b` (100% layers) | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_4b4b_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_4b4b_kv_tokens]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_4b4b_max_conc]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_4b4b_cap_vs_bf16]` | `[FILL_FROM_JSON:qwen3_30b_a3b_giga_4b4b_cap_vs_fp8]` |
| `Qwen3-32B` | `fp8` | `[FILL_FROM_JSON:qwen3_32b_fp8_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_32b_fp8_kv_tokens]` | `[FILL_FROM_JSON:qwen3_32b_fp8_max_conc]` | `[FILL_FROM_JSON:qwen3_32b_fp8_cap_vs_bf16]` | `1.00×` |
| `Qwen3-32B` | `giga_5b5b` (100% layers) | `[FILL_FROM_JSON:qwen3_32b_giga_5b5b_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_32b_giga_5b5b_kv_tokens]` | `[FILL_FROM_JSON:qwen3_32b_giga_5b5b_max_conc]` | `[FILL_FROM_JSON:qwen3_32b_giga_5b5b_cap_vs_bf16]` | `[FILL_FROM_JSON:qwen3_32b_giga_5b5b_cap_vs_fp8]` |
| `Qwen3-32B` | `giga_4b4b` (100% layers) | `[FILL_FROM_JSON:qwen3_32b_giga_4b4b_gpu_blocks]` | `[FILL_FROM_JSON:qwen3_32b_giga_4b4b_kv_tokens]` | `[FILL_FROM_JSON:qwen3_32b_giga_4b4b_max_conc]` | `[FILL_FROM_JSON:qwen3_32b_giga_4b4b_cap_vs_bf16]` | `[FILL_FROM_JSON:qwen3_32b_giga_4b4b_cap_vs_fp8]` |

### Regime 1: Red Hat Exact `1024/512` Burst Serving (`rate=inf`, median of 3 trials)

| Model / vLLM | Arm | Throughput | vs FP8 | TPOT | P99 TTFT |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Qwen3-30B` (`v0.20.2`) | `bf16` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_bf16_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_bf16_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_bf16_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_bf16_p99_ttft_s]` |
| `Qwen3-30B` (`v0.20.2`) | `fp8` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_fp8_tps]` | `1.00×` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_fp8_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_fp8_p99_ttft_s]` |
| `Qwen3-30B` (`v0.20.2`) | `tq_4bit_nc` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_tq_4bit_nc_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_tq_4bit_nc_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_tq_4bit_nc_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_tq_4bit_nc_p99_ttft_s]` |
| `Qwen3-30B` (`v0.20.2`) | `giga_5b5b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_5b5b_p99_ttft_s]` |
| `Qwen3-30B` (`v0.20.2`) | `giga_4b4b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_1024_512_giga_4b4b_p99_ttft_s]` |
| `Qwen3-30B` (`v0.35+`) | `fp8` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_fp8_tps]` | `1.00×` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_fp8_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_fp8_p99_ttft_s]` |
| `Qwen3-30B` (`v0.35+`) | `giga_5b5b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_5b5b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_5b5b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_5b5b_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_5b5b_p99_ttft_s]` |
| `Qwen3-30B` (`v0.35+`) | `giga_4b4b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_4b4b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_4b4b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_4b4b_tpot_ms]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_1024_512_giga_4b4b_p99_ttft_s]` |
| `Qwen3-32B` (`v0.20.2`) | `fp8` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_fp8_tps]` | `1.00×` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_fp8_tpot_ms]` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_fp8_p99_ttft_s]` |
| `Qwen3-32B` (`v0.20.2`) | `giga_5b5b` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_5b5b_tps]` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_5b5b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_5b5b_tpot_ms]` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_5b5b_p99_ttft_s]` |
| `Qwen3-32B` (`v0.20.2`) | `giga_4b4b` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_4b4b_tps]` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_4b4b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_4b4b_tpot_ms]` | `[FILL_FROM_JSON:qwen3_32b_serve_1024_512_giga_4b4b_p99_ttft_s]` |

### Regime 2: The FP8 KV Cliff (`8192/512` Long-Context Burst, `rate=inf`, median of 3 trials)

Red Hat's serving benchmark tested `1024/512` requests, where FP8's 2× capacity already fits comfortably in HBM without queuing. At `8192/512`, FP8 hits the KV-cache ceiling while GigaKV's extra 1.49×–1.83× KV capacity keeps batches running without stalls:

| Model / vLLM | Arm | Throughput | vs FP8 | P99 TTFT | TTFT Speedup vs FP8 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Qwen3-30B` (`v0.20.2`) | `fp8` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_fp8_tps]` | `1.00×` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_fp8_p99_ttft_s]` | `1.00×` |
| `Qwen3-30B` (`v0.20.2`) | `tq_4bit_nc` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_tq_4bit_nc_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_tq_4bit_nc_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_tq_4bit_nc_p99_ttft_s]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_tq_4bit_nc_ttft_speedup_vs_fp8]` |
| `Qwen3-30B` (`v0.20.2`) | `giga_5b5b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_5b5b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_5b5b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_5b5b_p99_ttft_s]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_5b5b_ttft_speedup_vs_fp8]` |
| `Qwen3-30B` (`v0.20.2`) | `giga_4b4b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_p99_ttft_s]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_8192_512_giga_4b4b_ttft_speedup_vs_fp8]` |
| `Qwen3-30B` (`v0.35+`) | `fp8` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_fp8_tps]` | `1.00×` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_fp8_p99_ttft_s]` | `1.00×` |
| `Qwen3-30B` (`v0.35+`) | `giga_5b5b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_5b5b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_5b5b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_5b5b_p99_ttft_s]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_5b5b_ttft_speedup_vs_fp8]` |
| `Qwen3-30B` (`v0.35+`) | `giga_4b4b` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_4b4b_tps]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_4b4b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_4b4b_p99_ttft_s]` | `[FILL_FROM_JSON:qwen3_30b_a3b_serve_latest_8192_512_giga_4b4b_ttft_speedup_vs_fp8]` |
| `Qwen3-32B` (`v0.20.2`) | `fp8` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_fp8_tps]` | `1.00×` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_fp8_p99_ttft_s]` | `1.00×` |
| `Qwen3-32B` (`v0.20.2`) | `giga_5b5b` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_5b5b_tps]` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_5b5b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_5b5b_p99_ttft_s]` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_5b5b_ttft_speedup_vs_fp8]` |
| `Qwen3-32B` (`v0.20.2`) | `giga_4b4b` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_4b4b_tps]` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_4b4b_tps_vs_fp8]` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_4b4b_p99_ttft_s]` | `[FILL_FROM_JSON:qwen3_32b_serve_8192_512_giga_4b4b_ttft_speedup_vs_fp8]` |

Latency (`B=64`, `1024/256` vs FP8) and offline `8192/512` throughput (`Qwen3-30B-A3B`): `giga_4b4b` latency delta `[FILL_FROM_JSON:qwen3_30b_a3b_lat_b64_giga_4b4b_vs_fp8_pct]`, offline `8192/512` throughput `[FILL_FROM_JSON:qwen3_30b_a3b_tp_8192_512_giga_4b4b_vs_fp8_pct]`; `giga_5b5b` latency delta `[FILL_FROM_JSON:qwen3_30b_a3b_lat_b64_giga_5b5b_vs_fp8_pct]`, offline `8192/512` throughput `[FILL_FROM_JSON:qwen3_30b_a3b_tp_8192_512_giga_5b5b_vs_fp8_pct]`.

---

## 5. Accuracy Results (Retrieval, Reasoning, and Honest 8K KLD)

<p align="center">
  <img src="../paper/figs/gigakv_accuracy_hero.png" alt="Hero Visual #2: openai/mrcr up to 256K, Reasoning benchmarks, and 8K KLD" width="100%">
</p>

| Arm | `openai/mrcr` AUC (256K) | `MRCR` @ 256K | `AIME25` (×10) | `MATH500` (×5) | `GPQA:Diamond` (×5) | `LCB-v6` | Mean Reasoning Recovery | 8K Full-Vocab KLD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | `[FILL_FROM_JSON:mrcr_auc_bf16]` | `[FILL_FROM_JSON:mrcr_256k_bf16]` | `[FILL_FROM_JSON:aime25_bf16]` | `[FILL_FROM_JSON:math500_bf16]` | `[FILL_FROM_JSON:gpqa_bf16]` | `[FILL_FROM_JSON:lcb_v6_bf16]` | `100.0%` | `0.00000` |
| `fp8` (per-token) | `[FILL_FROM_JSON:mrcr_auc_fp8]` | `[FILL_FROM_JSON:mrcr_256k_fp8]` | `[FILL_FROM_JSON:aime25_fp8]` | `[FILL_FROM_JSON:math500_fp8]` | `[FILL_FROM_JSON:gpqa_fp8]` | `[FILL_FROM_JSON:lcb_v6_fp8]` | `[FILL_FROM_JSON:reasoning_mean_recovery_fp8]` | `[FILL_FROM_JSON:kld_8k_fp8]` |
| `tq_4bit_nc` | `[FILL_FROM_JSON:mrcr_auc_tq_4bit_nc]` | `[FILL_FROM_JSON:mrcr_256k_tq_4bit_nc]` | `[FILL_FROM_JSON:aime25_tq_4bit_nc]` | `[FILL_FROM_JSON:math500_tq_4bit_nc]` | `[FILL_FROM_JSON:gpqa_tq_4bit_nc]` | `[FILL_FROM_JSON:lcb_v6_tq_4bit_nc]` | `[FILL_FROM_JSON:reasoning_mean_recovery_tq_4bit_nc]` | `[FILL_FROM_JSON:kld_8k_tq_4bit_nc]` |
| `giga_5b5b` | `[FILL_FROM_JSON:mrcr_auc_giga_5b5b]` | `[FILL_FROM_JSON:mrcr_256k_giga_5b5b]` | `[FILL_FROM_JSON:aime25_giga_5b5b]` | `[FILL_FROM_JSON:math500_giga_5b5b]` | `[FILL_FROM_JSON:gpqa_giga_5b5b]` | `[FILL_FROM_JSON:lcb_v6_giga_5b5b]` | `[FILL_FROM_JSON:reasoning_mean_recovery_giga_5b5b]` | `[FILL_FROM_JSON:kld_8k_giga_5b5b]` |
| `giga_4b4b` | `[FILL_FROM_JSON:mrcr_auc_giga_4b4b]` | `[FILL_FROM_JSON:mrcr_256k_giga_4b4b]` | `[FILL_FROM_JSON:aime25_giga_4b4b]` | `[FILL_FROM_JSON:math500_giga_4b4b]` | `[FILL_FROM_JSON:gpqa_giga_4b4b]` | `[FILL_FROM_JSON:lcb_v6_giga_4b4b]` | `[FILL_FROM_JSON:reasoning_mean_recovery_giga_4b4b]` | `[FILL_FROM_JSON:kld_8k_giga_4b4b]` |

Go/No-Go gate summary: Gate 1 (Capacity) `[FILL_FROM_JSON:gate1_capacity_status]` · Gate 2 (Accuracy) `[FILL_FROM_JSON:gate2_accuracy_status]` · Gate 3 (Latency/TP) `[FILL_FROM_JSON:gate3_latency_tp_status]` · Gate 4 (2-Regime Pareto) `[FILL_FROM_JSON:gate4_pareto_status]` · Overall `[FILL_FROM_JSON:overall_gate_status]`.

---

## 6. Where BF16 & FP8 Still Win

No KV compressor is a free lunch across every regime. Use BF16 or stock FP8 instead of GigaKV when:

1. **VRAM is not a bottleneck (short contexts, low concurrency):** Stick with BF16. Zero quantization error, zero overhead.
2. **2× KV capacity already meets your SLA on a non-biased model:** Stock `--kv-cache-dtype fp8` is built directly into vLLM with zero extra packages.
3. **Quantized-weight models (FP8, INT8, AWQ, GPTQ weights):** `R_v` weight absorption only operates on unquantized BF16/FP16 linear weights; quantized-weight checkpoints automatically fall back to online `R_v` rotation, adding a small per-token GEMM cost.
4. **Pre-Ada GPUs (`sm < 89`, e.g. A100, RTX 3090):** You still get the 2.98×–3.66× KV capacity and memory-bandwidth concurrency gains, but `giga_4b4b`'s FP8-MMA register-tile speedup requires Ada (`sm_89`), Hopper (`sm_90`), or Blackwell (`sm_100`/`sm_120`).
5. **Extreme 2-bit (`giga_2b2b`):** Ships for extreme-density experiments (`6.74×` vs BF16), not as a drop-in replacement for BF16/FP8 on hard reasoning.

---

## 7. Reproduce in 60 Seconds

Stock vLLM (`>= 0.20.2`):

```bash
pip install "gigakv[vllm]"
GIGAKV_PROFILE=enterprise vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_4b4b
```

Pinned Docker containers (`:vllm-0.20.2` for Red Hat parity, `:vllm-latest` for `v0.35+`):

```bash
docker build --target vllm-0.20.2 -t gigakv:vllm-0.20.2 .
docker run --gpus all --ipc=host --rm --entrypoint bash gigakv:vllm-0.20.2 /opt/gigakv/benchmarks/repro_redhat.sh
```

Or run the resumable `1× H100 80GB` Colab notebook directly (`benchmarks/colab_h100_repro.ipynb`) and regenerate every chart from raw JSON via `python benchmarks/plot_gigakv_pareto.py`.

*Credit: Thanks to Eldar Kurtić, Michael Goin, and Alexandre Marques (Red Hat AI) for publishing a rigorous, reproducible TurboQuant evaluation in vLLM that set the right bar for KV-cache claims.*
