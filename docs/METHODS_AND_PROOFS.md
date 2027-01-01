# GigaKV: Method Details, Formal Verification Scope, and v2/v3 Ablation Archive

This document holds the mathematical specification, decode kernel physics, Lean 4 formal verification scope, and earlier v2/v3 small-scale ablation tables moved out of the top-level [README.md](../README.md).

> Note on naming: GigaKV (`gigakv==0.5.1`) was formerly developed under the working name ManifoldKV. It was renamed prior to public launch to avoid colliding with Datta et al., *"ManifoldKV: Training-Free KV Cache Compression via Euclidean Outlier Detection"* (`arXiv:2602.08343`, a KV-eviction method). The `manifold_kv` package shim and `manifold_*` dtype aliases remain 1:1 compatible.

---

## 1. Codec & Wire Format (`B=64` Paged Sub-Blocks)

Real LLM KV caches violate the zero-mean isotropic Gaussian assumption in two ways:
1. Tokens within a head share a large static DC offset (up to `μ = +316` in `Qwen2.5`'s `k_proj.bias`), consuming dynamic range under low-bit quantization.
2. Heavy-tailed outlier channels steal quantization levels from the rest of the head dimension.

GigaKV addresses both without calibration or training in four steps per 64-token paged sub-block:

1. **Frozen Haar-Orthogonal Rotation (`x @ R`):** Multiplies each head vector by a seeded orthogonal matrix `R` (0 stored bytes) to disperse outlier spikes evenly across coordinates.
2. **Sub-Block FP16 Rotated DC Centering + 0-Byte Sign-Bit Gate (`mu_b`, `g_t`):** Stores one shared FP16 rotated mean vector `mu_b` per 64-token sub-block (`4 B/head/tok` per side at `D=128`). For each token `t`, centering is applied only when it strictly lowers residual energy:
   `g_t = 1[||x_t - mu_b||_2^2 < ||x_t||_2^2]`.
   Because per-token magnitude scales `s_t > 0` are non-negative, the 1-bit gate `g_t` is packed into bit 15 (sign bit) of the FP16 scale at 0 extra bytes. Using FP16 (rather than FP8) for `mu_b` and `s_t` prevents exponent-ULP collapse on high-bias heads and preserves small residuals at 5 bits.
3. **Scalar Lloyd-Max Packing & Exact Scale Estimators:**
   - Keys use finite-`D` exact projection scaling `s_t* = ||y_t||_2^2 / <q_t, y_t>` (`<q_hat_t, y_t> = ||y_t||_2^2`), preserving inner products in rotated residual space without Gaussianity assumptions.
   - Values use OLS / coherence-aware scaling `c* = (1 - delta_b + delta_b * (rho_eta / rho_V))^-1`.
   - Positions `0..3` of every sequence are kept as exact BF16 attention sinks (`<0.4%` overhead at 1K context, `<0.05%` at 8K).
   - 0-byte fused post-RoPE Cauchy-Schwarz diagonal scaling (`R_k = diag(d*^-1) Q`, `R_q = diag(d*) Q`) preserves exact dot products for every RoPE angle and NoPE coordinate.
4. **Rotated-Space Decode + Guarded `R_v` Weight Absorption:**
   - Queries are rotated once (`q @ R_q`), so `Q K^T` executes directly in rotated space with zero per-token Key unrotation.
   - Under `GIGAKV_PROFILE=enterprise` (`--profile enterprise`), `absorb_value_rotation_into_model()` folds `R_v^T` into `W_V` (`W'_{V,k} = R_v^T W_{V,k}`, `b'_{V,k} = b_{V,k} R_v`) and `R_v` into `W_O` (`W'_{O,q} = W_{O,q} R_v`) at model load, eliminating both online value/output rotation GEMMs (50% of per-layer rotation overhead).
   - **Strict safety guards:** Absorption runs atomically (validating both `V`/`QKV` and `O` before mutating either tensor), *only* on unquantized `bfloat16`/`float16`/`float32` linear layers using `UnquantizedLinearMethod` (no `weight_scale`/`qweight`/`scales`/`zeros`), skips layers with non-uniform `v_norm`, verifies explicit `rotation_matrix.shape == (D, D)` for heterogeneous `head_dim` models, and resolves local Tensor-Parallel KV head counts via `qkv_proj.output_sizes` / `attn.num_kv_heads` (never falling back to global `num_key_value_heads`). Quantized-weight or mixed-precision layers honor per-layer absorption flags and automatically fall back to online `R_v` rotation.

### Wire Byte Accounting (`D=128`, vs `512 B/h/t` BF16 / `256 B/h/t` FP8)

| Preset (`giga_*`) | Compat Alias | K / V Bits | `D=128` B/h/t | vs BF16 | vs FP8 | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `giga_5b5b` | `manifold_5b5b_fp16` | 5b / 5b | `172.0` | `2.98×` | `1.49×` | **Default** hero preset (quality-first) |
| `giga_4b4b` | `manifold_4b4b` | 4b / 4b | `140.0` | `3.66×` | `1.83×` | Hero preset (high density/throughput) |
| `giga_2b2b` | `manifold_2b2b` | 2b / 2b | `76.0` | `6.74×` | `3.37×` | Extreme-density experimental |

Other historical/experimental presets remain importable in `gigakv/layout.py` (including asymmetric `manifold_4b_s4d2b`, `manifold_4b2b`, `manifold_3b3b`, `manifold_1b1b`, and 4D `S4D-2b` / 8D `E8` lattices) but are excluded from hero enterprise launch claims until validated at 30B–70B scale.

---

## 2. Decode Kernel Physics & vLLM V1 Execution

Single-token GQA decode (`q_len = 1`, `G = 8` on `Qwen3-30B-A3B`, `Qwen3-32B`, and `Llama-3.3-70B`) is strictly **HBM bandwidth-bound**: arithmetic intensity is `AI ~ 12 FLOP/B` against H100's FP16 Tensor Core ridge of `~295 FLOP/B`.

- **Why TurboQuant loses 40–52% throughput:** Unpacking low-bit codes to BF16 and unrotating every Key/Value vector creates ALU and register pressure that fails to hide behind HBM reads.
- **How GigaKV stays fast:**
  - `giga_4b4b` auto-dispatches L1-cached LUT unpack into **FP8-MMA** on `sm >= 89` (Ada, Hopper, Blackwell) without requiring `m_act >= 32`. It uses a DP-optimal `float8_e4m3fn`-aligned 4-bit codebook (`g_i = alpha * c_i` on the exact E4M3FN grid, with `1/alpha` absorbed into `s_t` at 0 extra bytes and 0 extra ops), cutting E4M3FN codebook MSE penalty by `6.7×` (`20.192 dB` vs continuous `20.222 dB`, `-0.030 dB`). In bandwidth-bound decode, FP8-MMA's benefit comes primarily from **halving register tile footprint (`TILE_T=64`)**, not raw Tensor Core FLOPs.
  - `giga_5b5b` defaults to tuned **FP16-MMA** (`GIGAKV_5B_FP8_MMA=0`) with continuous 5-bit Lloyd-Max (`26.012 dB`). Even with a DP-optimal E4M3FN-aligned 5-bit codebook (`5.4×` lower codebook penalty than naive E4M3FN), quantizing `Q` to `float8_e4m3fn` (3-bit mantissa) imposes an irreducible `q_fp8` floor (`NMSE ≈ 7.3e-4`, ~29% of 5-bit MSE). Setting `GIGAKV_5B_FP8_MMA=1` atomically switches both encode and decode to the DP-optimal E4M3FN 5-bit codebook for H100 KLD/TPOT ablation.
  - Single-split decode (`ns == 1`, `absorbed_rv=True`, no sinks) writes directly to `out_dtype` instead of allocating an intermediate FP32 `mid_o` buffer, and passes `num_stages=3` on `sm90`/`sm100`.
  - `GIGAKV_PROFILE=enterprise` sets `VLLM_MANIFOLD_AUTO_DEMOTE=0` so `get_cudagraph_support()` keeps FULL CUDA graphs (`UNIFORM_SINGLE_TOKEN_DECODE` / `UNIFORM_BATCH`) active; first-chunk prefill fast-paths to FlashAttention on raw `(q, k, v)`, and paged prefill uses a bounded `<= 16 MiB` slab rather than gigabyte BF16 history buffers.

---

## 3. Lean 4 Formal Verification (Honest Scope)

[lean/ManifoldKV.lean](../lean/ManifoldKV.lean) (`2,136` lines, 13 theorems + Propositions 1–3, `0 sorry`s) compiles with `cd lean && lake build`.

**What Lean 4 DOES verify:**
- Finite-dimensional real-algebraic identities over `Fin D -> R`:
  - Proposition 1(1)–(3): exact finite-`D` projection inner-product preservation `dot (projHat q y) y = normSq y`, residual orthogonality, Pythagorean norm inflation, Cauchy-Schwarz diagonal optimality, RoPE commutation, and value coherence optimal scale `c*`.
  - Proposition 2–3: Sylvester-Hadamard rotated mean identity, pointwise optimality of the 0-byte DC gate `g_t`, Jensen gap, and Hadamard-space value accumulation factorization.
  - Theorems 1–13: structured-manifold rate-distortion decomposition vs isotropic sphere lower bounds, KKT water-filling asymmetric bit allocation, 1-bit norm-inflation bounds, Zador lattice constant hierarchy `C(E8) < C(D4) < C(A2) < C(Z)`, IEEE-754 FP16 vs FP8/INT4 ULP non-collapse bounds, APC prefix-cache invariance (`P=16`), softmax forward-KL perturbation upper bound, Dual-Band DC Dirichlet attenuation, and 2-plane `Manifold-Nested` orthogonality.

**What Lean 4 DOES NOT verify:**
- It does **not** prove Triton/CUDA GPU kernel correctness, shared-memory synchronization, register spilling, `bfloat16`/`float8_e4m3fn` rounding behavior on hardware, vLLM block-table wiring, or downstream LLM accuracy.
- Those properties are tested empirically via `pytest`, `compute-sanitizer`, 150 SHA-256 golden cross-engine conformance vectors ([results/conformance_v2/manifest.json](../results/conformance_v2/manifest.json)), and end-to-end `vllm bench` + downstream evaluation suites.

---

## 4. Historical v2 / v3 Ablation & Small-Scale Archive

The tables below preserve earlier v2/v3 offline rate-distortion, small-model CUDA serving, and Intel Xe2 (`xe-serve`) measurements from [results/paper_v3_findings.md](../results/paper_v3_findings.md). They are **diagnostic/historical results** (1.5B–8B CUDA / 35B Arc Pro B70) and are kept strictly separate from the H100 30B/32B/70B Red Hat parity benchmarks in [docs/LAUNCH_BLOG.md](LAUNCH_BLOG.md).

### 4.1 Six-Model 8K Rate-Distortion (Mean Forward KL, `n=30` held-out docs/model)

| Model (Native BF16) | `TQ+CS` | `TQ+DC+_nc` | `KIVI` | `KVQ` | `Kitty` (+16% B) | `Polar+DC` | `SKVQ+CS` | **2b2b** | `MXFP4` | `NVFP4` | **4b4b** | `FP8` | **5b5b** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B` | .04748 | .01575 | .03336 | .01766 | .01948 | .04576 | .02466 | **.01517** | .01257 | .00551 | **.00145** | .00098 | **.00084** |
| `Qwen3-8B` (QKN) | .11563 | .03330 | .05194 | .03565 | **.02189** | .06279 | .02988 | .02413 | .01963 | .00619 | **.00186** | .00114 | **.00101** |
| `Qwen3-4B` (QKN) | .15133 | .03895 | .05540 | .03326 | **.02203** | .08165 | .03295 | .02754 | .02090 | .00678 | **.00201** | .00105 | **.00104** |
| `Qwen2.5-1.5B` | 4.631* | .02949 | .08504 | .03395 | .04294 | .06808 | .04344 | **.02911** | 5.976* | 7.898* | **.00232** | 4.608* | **.00126** |
| `LFM3-1.7B` (hybrid) | .02837 | .01490 | .03882 | .01756 | .02224 | .05154 | .02768 | **.01409** | .00629 | .00329 | **.00136** | .00084 | **.00082** |
| `Qwen3.5-4B` (`D=256`) | .06511 | .04106 | .06809 | .06439 | .05586 | .07545 | .04555 | **.04005** | .01541 | .01001 | **.00568** | **.00239** | .00253 |

<sub>*Layer-0 static <code>k_proj.bias</code> (max `+316.0`) degrades uncentered quantizers without per-token/sub-block centering. On QK-norm `Qwen3-4B/8B`, higher-byte mixed-precision `Kitty` (+16% KV bytes) wins raw 2-bit KL, while 2b2b uses fewer bytes and beats `Kitty` on 4/6 models. At 4-bit, `4b4b` beat `MXFP4` and `NVFP4` on 180/180 docs; at 5-bit, `5b5b` beat per-token `FP8` on 5/6 models.</sub>

### 4.2 Small-Scale Downstream Benchmarks (`MATH-500`, `LongBench-8`, 13-Task `RULER 32K`)

| vLLM KV Format | `Qwen3-4B` MATH-500 | `Qwen3-4B` LongBench-8 (TOST ±2pt) | `Llama-8B` MATH-500 | `Qwen2.5-1.5B` MATH-500 | `Qwen3-4B` RULER 32K (`All13` / `NIAH8` / `mk3` / `vt`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `auto` (BF16) | 75.00% | 41.97 | 40.40% | 49.40% | 84.74% / 100.0% / 100% / 100% |
| `fp8` (E4M3) | 75.20% | 41.79 | 40.60% | 2.20%* | — |
| `tq_4bit_nc+cs` | 74.60% | 39.36 | 38.60% | 43.80% | 84.36% / 99.4% / 95.0% / 100% |
| `kivi_2b2b` (`G=64`) | 69.80% | 39.98 | 33.60% | 32.80% | 78.49% / 92.0% / 65.0% / 82.5% |
| `giga_5b5b` | 74.40% | 42.33 | — | 52.40% | — |
| `giga_4b4b` | 74.40% | 42.26 | 39.20% | 48.80% | 84.74% / 100.0% / 100% / 100% |
| `giga_2b2b` | 72.80% | 40.85 | 39.00% | 44.40% | 84.11% / 98.9% / 100% / 100% |

<sub>*Stock uncalibrated vLLM <code>fp8</code> collapses on <code>Qwen2.5-1.5B</code>'s <code>+316</code> Layer-0 bias.</sub>

### 4.3 Consumer GPU & Single-Card Diagnostics

**12 GB RTX 3060 (`Qwen3-4B-Instruct-2507` W8A16, `gpu_mem=0.85`, 16 seqs):**

| Format | KV Tokens | Cap Ratio | `B=1, 16K` (tok/s) | `B=4, 8K` | `B=8, 8K` | `B=8, 12K` | `B=8, 16K` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `auto` (BF16) | 33,840 | 1.00× | 41.7 | 114.1 | OOM | OOM | OOM |
| `turboquant_4bit_nc` | 104,160 | 3.08× | 24.4 | 53.5 | 70.6 | 48.8 | OOM |
| `kivi_2b2b` | 223,744 | 6.61× | 50.1 | 146.5 | 199.6 | 155.2 | 127.6 |
| `giga_5b5b` | 104,000 | 3.07× | 44.3 | 125.5 | 163.2 | 122.2 | OOM |
| `giga_4b4b` | 127,872 | 3.78× | 47.5 | 138.7 | 186.7 | 142.2 | OOM |
| `giga_2b2b` | 235,392 | 6.96× | 48.6 | 146.0 | 199.8 | 154.4 | 125.9 |

**30.3 GiB Intel Arc Pro B70 (`Qwen4-35B-A3B` in merged `xe-serve`, 64K / 128K / 256K):**

| KV Mode | 64K `B_max` | 64K Peak (`tok/s`) | 128K `B_max` | 128K Peak (`tok/s`) | 256K `B_max` | 256K Peak (`tok/s`) | 256K vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | 7 | 208.8 | 3 | 161.8 | 1 | 30.1 | 1.0× |
| `int8` | 12 | 424.6 | 6 | 296.8 | 3 | 210.9 | 7.0× |
| `int4` | 18 | 343.1 | 10 | 290.0 | 5 | 199.6 | 6.6× |
| `manifold_5b` | 16 | 384.9 | 9 | 305.3 | 5 | 213.3 | 7.1× |
| `manifold_4b` | 19 | 418.4 | 11 | 327.6 | 6 | 250.9 | 8.3× |
| `manifold_2b` | 27 | 579.8 | 18 | 465.3 | 10 | 336.8 | 11.2× |

### 4.4 Experimental 2-Bit Lattice Notes (`S4D-2b` / `E8`)

At `76/148/292 B/head/tok` (`D ∈ {128, 256, 512}`), the experimental 4D `S4D-2b` lattice packs 4 signed coordinates per byte with a 1–2 KB L1 LUT (no Viterbi DP). In offline 8K KLD evaluations, `S4D-2b` outperformed `SealKV` (`Dao-AILab/sealkv-kv-quant-inference`) by `1.61×` on `Qwen3-8B` (`0.02054` vs `0.03300`) and `1.50×` on `Qwen3-30B-A3B` (`0.01869` vs `0.02802`), while supporting `D ∈ {256, 512}` where `SealKV` is hardcoded to `D=128`. On isolated Blackwell `sm_120` decode-attention microbenchmarks (`T=16K`, up to `B=1024`), fused LUT FP8-MMA decode achieved `1.08×–2.22×` over BF16/FP8 microbenchmark baselines (note: isolated kernel microbenchmarks are not end-to-end `vllm bench serve` results).

---

## 5. Reproducing Historical Scripts & Lean Proofs

```bash
# Verify Lean 4 algebraic identities (2,136 lines, 0 sorrys)
cd lean && lake build

# Run historical v2 offline rate-distortion & small-scale serving scripts
python scripts/eval_round8_skvq_and_abl.py --device auto
python scripts/bench_vllm_cuda_qwen3_4b_rtx3060.py --gpu-mem 0.85 --max-num-seqs 16
```
