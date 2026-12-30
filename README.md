# ManifoldKV: Training-Free 2–5 Bit KV-Cache Compression via Gated FP16 Block DC, Algebraic $E_8$ / `S4D-2b` Lattices, and Native FP8-MMA Decode

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![vLLM PR](https://img.shields.io/badge/vLLM-PR%20%2372859-0072B2.svg)](https://github.com/vllm-project/vllm/pull/72859)
[![SGLang PR](https://img.shields.io/badge/SGLang-PR%20%2356384-1f77b4.svg)](https://github.com/sgl-project/sglang/pull/56384)
[![llama.cpp PR](https://img.shields.io/badge/llama.cpp-PR%20%2334119-2ca02c.svg)](https://github.com/ggml-org/llama.cpp/pull/34119)
[![xe-serve PR](https://img.shields.io/badge/xe--serve-PR%20%2399%20%2F%20%23651-0071c5.svg)](https://github.com/SergiioB/xe-serve/pull/651)
[![Lean 4](https://img.shields.io/badge/Lean%204-13%20Theorems%20Verified-6f42c1.svg)](lean/ManifoldKV.lean)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**ManifoldKV** is a formally verified (**13 machine-checked Lean 4 theorems**, `2,136` lines, `0 sorry`s), training-free, zero-calibration **2–5 bit paged KV-cache compressor** (`6.74×`–`2.98×` at `D=128`; `7.01×` at `D=512`) with a zero-fork stock `vLLM` V1 plugin, FULL CUDA-graph serving (`UNIFORM_SINGLE_TOKEN_DECODE` / `UNIFORM_BATCH`), and a fixed `16 MiB` pre-reserved chunk-and-merge FA2 prefill slab (or `0 B` opt-in direct Triton) even at `1M` context. It beats OCP `MXFP4` and Blackwell `NVFP4` on 180/180 documents at 4-bit, beats `TurboQuant` (`+CS, _nc`) across **6 modern architectures from 1.7B to 31.3B spanning `D ∈ {128, 256, 512}`** (by up to **`19.7×` KL** on `Qwen3-30B-A3B`), beats official 1024-state Viterbi **`SealKV`** (`Dao-AILab/sealkv-kv-quant-inference`) by **`1.50×–1.61×` KL** at 2 bits (while avoiding SealKV's **`1,237×` MSE collapse** at `μ=+316` and hardcoded `D=128` limit), and runs **faster than native `FP8` KV** (`1.08×–2.22×`) up to **`B=1024`** (`16.8M` active KV tokens on 96 GB Blackwell `sm_120`, where BF16 OOMs) and **faster than BF16 FlashAttention-2** across all bit-widths in production vLLM serving.

---

## How It Works (30-Second Intuition)

Standard low-bit KV quantizers treat every Key/Value vector as zero-mean noise. Real LLM KV caches break that assumption in two ways: (1) adjacent tokens share a huge static per-head DC offset (up to `μ = +316` in `Qwen2.5`), which blows up low-bit dynamic range, and (2) heavy-tailed outlier channels steal quantization precision from the rest of the head dimension.

ManifoldKV fixes both with **zero calibration and zero training** in four lightweight steps per 64-token KV page:

1. **Rotate (`x @ R`):** Multiply each head vector by a frozen Haar-orthogonal matrix `R` (rebuilt from a seed, **0 stored bytes**) so outlier spikes spread evenly across all coordinates into near-Gaussian values.
2. **Center with a 0-Byte Gate (`mu_b`, `g_t`):** Store one shared FP16 mean vector `mu_b` per 64-token sub-block (`4 B/head/tok` at `D=128`), and only subtract it for tokens where centering actually shrinks the vector norm. That 1-bit gate `g_t` hides in the unused sign bit (bit 15) of each token's positive FP16 scale — **0 extra bytes**.
3. **Quantize Keys & Values Asymmetrically:** Pack Keys with scalar Lloyd–Max (e.g., 4-bit, preserving sharp attention logits) and Values with the 4D `S4D-2b` lattice (2-bit, packing 4 signed coordinates per byte via a tiny 1–2 KB L1 LUT — no Viterbi DP).
4. **Stay in Rotated Space During Decode:** Queries are rotated once (`q @ R_q`), so dot products happen directly inside the compressed cache without unrotating every cached Key; exact BF16 attention sinks (tokens `0..3`) and an active local tail protect the highest-sensitivity positions.

### Minimal Python Example (Runs on CPU or GPU)

```python
import torch
import manifold_kv
from manifold_kv import codec

# 1. Pick a shipped preset: 4-bit Keys + 2-bit 4D-lattice Values (4.74x smaller than BF16)
cfg = manifold_kv.preset("manifold_4b_s4d2b")

# 2. Create a 256-token KV cache (T=256, H=8 KV heads, D=128) in BF16.
#    Inject a +300 outlier bias channel on Keys to mirror Qwen2.5's k_proj.bias.
torch.manual_seed(0)
T, H, D = 256, 8, cfg.head_dim
k = torch.randn(T, H, D, dtype=torch.bfloat16)
k[:, :, 0] += 300.0
v = torch.randn(T, H, D, dtype=torch.bfloat16)

# 3. Encode into 64-token paged sub-blocks (rotate -> FP16 DC center + 0-byte gate -> quantize)
blocks = codec.encode(k, v, cfg)

# Measure exact wire footprint vs uncompressed BF16 (512 B/head/tok at D=128)
wire_bytes = sum(codec.subblock_to_bytes(b, cfg).numel() for b in blocks)
bf16_bytes = (k.numel() + v.numel()) * 2

# 4. Decode back to BF16 and inspect compression ratio & relative L2 error
k_hat, v_hat = codec.decode(blocks, cfg, out_dtype=torch.bfloat16)
k_err = (k.float() - k_hat.float()).norm() / k.float().norm()
v_err = (v.float() - v_hat.float()).norm() / v.float().norm()

print(f"Compression: {bf16_bytes / wire_bytes:.2f}x ({wire_bytes / (T * H):.1f} B/head/tok vs 512.0 B BF16)")
print(f"Relative L2 error — Keys (with +300 DC bias): {k_err:.5f} | Values (S4D-2b): {v_err:.4f}")
```

---

## Install & Quickstart (Stock vLLM V1 — Zero Fork)

`manifold-kv` installs as a `vllm.general_plugins` out-of-tree plugin, auto-registering all 12 `manifold_*` KV-cache dtypes on stock `vLLM` V1 with zero patches or forks:

```bash
pip install -e ".[triton,vllm]"      # from source (v4/v5 full stack), or: pip install "manifold-kv[vllm]"
```

### 1. Standard Serving (Single Command, Recommended Default)

```bash
vllm serve Qwen/Qwen3-4B-Instruct-2507 \
  --kv-cache-dtype manifold_4b_s4d2b \   # 4-bit Keys + 2-bit S4D lattice Values (4.74x KV savings)
  --enable-prefix-caching                # bit-exact Automatic Prefix Caching (APC)
```

### 2. High-Concurrency Long-Context Agent Serving (FULL CUDA Graphs + Auto-Demotion)

```bash
MANIFOLD_KV_PROFILE=agent-parallel-longctx \  # bundles P=16 APC, Dual-Band DC, Value-Coherence, NoPE guards & FULL CGs
VLLM_MANIFOLD_AUTO_DEMOTE=1 \                 # dynamically drops Plane-1 VRAM under KV pressure instead of preempting
VLLM_MANIFOLD_MAX_DEMOTE_TIER=k4v2 \          # caps auto-demotion at lossless 4-bit Keys / 2-bit Values
manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 \
  --enable-prefix-caching                     # share system/repo prefixes across parallel agent trajectories
```

### 3. Co-Design with Frank Weights (Zero Online Value/Output Rotation GEMMs)

```bash
MANIFOLD_KV_PROFILE=agent-parallel-longctx \  # full v4/v5 agent serving stack
MANIFOLD_KV_ABSORBED_RV=1 \                   # skips online R_v GEMMs when R_v is pre-folded into W_V / W_O
vllm serve /path/to/frank-checkpoint \
  --quantization frank --load-format frank \  # load Frank-quantized weights
  --kv-cache-dtype manifold_4b_s4d2b \        # 4.74x KV compression
  --enable-prefix-caching
```

```bash
# Inspect all 12 preset byte budgets or dry-run the resolved vllm command
manifold-kv-serve --list-kv-cache-dtypes
manifold-kv-serve --dry-run Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b_s4d2b
```

### Shipped KV Presets (`D=128`, vs `512 B/head/tok` BF16 K+V)

| `--kv-cache-dtype` | K / V Format | B/head/token | vs BF16 | bpw | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `manifold_1b1b` | 1b / 1b | `44.0` | `11.64×` | `1.375` | Extreme capacity |
| `manifold_2b1b` | 2b / 1b | `60.0` | `8.53×` | `1.875` | Ultra-dense asymmetric |
| `manifold_2b2b` | 2b / 2b | `76.0` | `6.74×` | `2.375` | Scalar 2-bit baseline |
| `manifold_s4d_2b2b` | S4D-2b / S4D-2b | `76.0` | `6.74×` | `2.375` | 4D lattice (`1.5–1.6×` better KL than SealKV) |
| `manifold_3b2b` | 3b / 2b | `92.0` | `5.57×` | `2.875` | Asymmetric 3b/2b |
| `manifold_3b3b` | 3b / 3b | `108.0` | `4.74×` | `3.375` | Symmetric 3-bit |
| `manifold_4b2b` | 4b / 2b | `108.0` | `4.74×` | `3.375` | Asymmetric 4b Keys / 2b scalar Values |
| **`manifold_4b_s4d2b`** | **4b / S4D-2b** | **`108.0`** | **`4.74×`** | **`3.375`** | **Recommended default (`agent-parallel-longctx`)** |
| `manifold_4b3b` | 4b / 3b | `124.0` | `4.13×` | `3.875` | High-fidelity asymmetric |
| `manifold_4b4b` | 4b / 4b | `140.0` | `3.66×` | `4.375` | Lossless 4-bit (matches BF16 on RULER 32K) |
| `manifold_5b4b_fp16` | 5b / 4b | `156.0` | `3.28×` | `4.875` | Near-exact asymmetric |
| `manifold_5b5b_fp16` | 5b / 5b | `172.0` | `2.98×` | `5.375` | Beats per-token FP8 on 5/6 models |

<details>
<summary><b>Advanced v4 / v5 Controls, Plugin Helpers & In-Tree vLLM PR Branch</b></summary>

- `MANIFOLD_KV_PROFILE=agent-parallel-longctx`: enables `manifold_4b_s4d2b`, `VLLM_MANIFOLD_ANCHOR_PAGE_16=1`, `VLLM_MANIFOLD_DUAL_BAND_DC=1`, `VLLM_MANIFOLD_VALUE_COHERENCE=1`, `VLLM_MANIFOLD_AUTO_DEMOTE=1`, and `VLLM_MANIFOLD_MAX_DEMOTE_TIER=k4v2` (set `VLLM_MANIFOLD_ALLOW_K2_DEMOTE=1` for emergency `K2V2`).
- `MANIFOLD_KV_ABSORBED_RV=1`: skips online Value/Output rotation GEMMs when `R_v` is pre-folded into `W_V`/`W_O` (e.g., Frank).
- `VLLM_MANIFOLD_LOCAL_TAIL=auto`: enables the local tail ring only where needed (2b/3b, spec-decode, or auto-demote) and scales tail/sink/sink-map buffers to `max_num_seqs` + active dtype only; default direct compressed prefill uses **`0 B`** BF16 history scratch even at `max_model_len=1_048_576`.
- `VLLM_MANIFOLD_VALUE_SCALE=proj_exact`: optional override for sparse-global hybrid models with low Value coherence.
- **In-Tree vLLM PR (`vllm-project/vllm#72859`):** If running `riceharvest/vllm@feat/manifold-kv`, pass `--kv-cache-dtype manifold_{2b2b,s4d_2b2b,4b4b,5b5b_fp16}` directly to `vllm serve` without installing the out-of-tree plugin.

```python
import manifold_kv                      # PRESETS, ManifoldKVConfig, list_dtypes()
import manifold_kv.plugin as plugin     # safe to import even without vLLM installed

plugin.handlers()["manifold_4b_s4d2b"].bytes_per_head_per_token()   # 108.0
plugin.page_geometry(num_kv_heads=8, dtype="manifold_4b_s4d2b")     # vLLM page layout in bytes
plugin.register()                                                   # auto-invoked by vLLM entry point
```

</details>

---

## What's New in ManifoldKV v4 / v5 (Long-Horizon Agent Serving & FULL CUDA Graphs)

- **Asymmetric `manifold_4b_s4d2b` + `S4D-2b++` + online Value-Coherence `c_b*`:** pairs 4-bit Keys with 2-bit 4D `S4D-2b` lattice Values (`108 B/head/tok`, `4.74×` compression) plus 16-shape SWAR sign-XOR and coherence-aware Value scaling.
- **APC-safe `P=16, M=4` Causal Anchor-Pages & FP64-Reanchored Dual-Band DC (Theorems 11–12):** bit-exact prefix caching at `P=16` token granularity with zero phase drift out to `900K+` context and a fused Triton `P=16` store kernel.
- **Physical 2-Plane `Manifold-Nested` Auto-Demotion (Theorem 13) & NoPE Guard:** dynamically releases Plane-1 VRAM under KV pressure (`K4V4 -> K4V2` default cap via `VLLM_MANIFOLD_MAX_DEMOTE_TIER=k4v2`), automatically detects NoPE (`rope_theta == 0`) / high-gain post-QK-norm layers to enforce erasure-zeroing & `>=4b` Keys, and supports zero-GEMM `MANIFOLD_KV_ABSORBED_RV=1` co-design with [Frank](https://github.com/riceharvest/frank).
- **FULL CUDA Graphs (`UNIFORM_BATCH`) & 1M-Context Scratch Hardening:** restores FULL CUDA graphs under `agent-parallel-longctx` (`130.8 / 451.4 / 1,257.8 / 1,825.0 tok/s` at `B=1, 4, 16, 32` — **`10.0–13.8×`** faster than pre-fix eager; **`45.3×`** faster at `B=4` with `UniSpec K=4`), drops `max_model_len=1_048_576` default BF16 history scratch from `2.00 GiB` to **`0 B`** (capped `<= 4–16 MiB` chunk-and-merge fallback), and sets `VLLM_MANIFOLD_LOCAL_TAIL=auto` with `max_num_seqs`-scaled tail/sink buffers.

---

## Headline Results & Figures

### 1. ManifoldKV v3 — `E8` / `S4D-2b` Lattices (`1.7B–31.3B`), SealKV Head-to-Head & Blackwell `B=1024` Roofline

<p align="center">
  <img src="paper/figs/fig5_v3_6model_pareto.png" alt="ManifoldKV v3 6-Model Pareto Frontier across 1.7B-31.3B and D=128/256/512" width="100%">
</p>

<p align="center">
  <img src="paper/figs/fig6_v3_highbatch_roofline.png" alt="ManifoldKV v3 High-Batch Roofline on L4 and Blackwell sm_120 plus Bias-316 Resilience Audit" width="100%">
</p>

- **13 Machine-Checked Lean 4 Theorems ([lean/ManifoldKV.lean](lean/ManifoldKV.lean), `2,136` lines, `0 sorry`s):** Formally proves structured-manifold Shannon-lower-bound violation over TurboQuant's $\mathbb{S}^{d-1}$ bound, strict Zador lattice hierarchy $C(E_8) < C(D_4) < C(A_2) < C(\mathbb{Z})$ over 2D `HayateQuant`, forward softmax $\mathrm{KL} \le \frac{3}{4}\mathrm{Var}_p(\epsilon)$, extreme-value long-context retrieval scaling, IEEE-754 FP16 vs. FP8/INT4 DC non-collapse (Theorem 5), native FP8-MMA Key & Value DC-bias immunity, super-high-batch (`B ≥ 1024`) enterprise serving (`tail_dtype="fp8"`, APC/CP, RDMA PD-disaggregation, MTP rollback, Best-of-$N$ CoW), plus v4/v5 Theorems 11–13 (Dual-Band Dirichlet attenuation, `P=16` Causal Anchor-Page APC invariance, and 2-plane `Manifold-Nested` orthogonality/monotonicity).
- **Hardware-Fast `S4D-2b` & Algebraic `E8` Voronoi (`1.7B → 31.3B`, `D ∈ {128, 256, 512}`):** At identical `76/148/292 B/head/tok` budgets (`6.74×/6.92×/7.01×`), `S4D-2b` packs 4 signed coordinates per byte with a 1-KB FP8 / 2-KB FP16 L1 LUT (zero Viterbi DP, zero runtime lattice reductions) — beating 8D `E8`, v2 scalar, `TurboQuant-2b` (by **`19.7×` KL** on `Qwen3-30B-A3B`), and official 1024-state Viterbi **`SealKV`** (`Dao-AILab/sealkv-kv-quant-inference`) by **`1.61×` KL** on `Qwen3-8B` (`0.02054` vs. `0.03300`) and **`1.50×` KL** on `Qwen3-30B-A3B` (`0.01869` vs. `0.02802`), while scaling natively to `Qwen3.8-27B` (`D=256`: `0.00712`, `-32.7%` vs. scalar) and `Gemma-4-31B-it` (`D=512`: `0.45601`, `-12.9%` vs. scalar) where SealKV is unsupported (`D=128` hardcoded) and avoiding SealKV's **`1,237×` MSE collapse** (`122.13` vs. `0.0988`) under `Qwen2.5`'s `μ=+316` bias.
- **Native FP8-MMA & 4-Way Planar Decode Beating Native `FP8` up to `B=1024`:** Verified on NVIDIA L4 (`sm_89`, `0` register spills) and 96 GB Blackwell RTX PRO 6000 (`sm_120`, `0` `compute-sanitizer` errors, `0.056%–0.171%` error at `bias=+316/-190`), beating native `FP8` by **`1.08×–2.22×`** across every HBM-bound batch up to `B=1024, T=16K` (`16.8M` active KV tokens where BF16 OOMs even on 96 GB VRAM), plus **150 SHA-256 golden cross-engine conformance vectors** ([results/conformance_v2/manifest.json](results/conformance_v2/manifest.json)). Full ledger: [results/paper_v3_findings.md](results/paper_v3_findings.md).

### 2. Live End-to-End Serving & Cross-Engine Batch Scaling (`vLLM`, `SGLang`, `xe-serve`, `TensorFold`, `llama.cpp`, `Strata`)

<p align="center">
  <img src="paper/figs/fig8_v3_live_engines_e2e.png" alt="Live Cross-Engine Serving (vLLM & SGLang), Blackwell sm_120 PR Scaling vs Native FP8, and TensorFold All-Bit-Width HBM Bandwidth" width="100%">
</p>

<p align="center">
  <img src="paper/figs/fig7_v3_batch_scaling_xeserve.png" alt="Empirical Multi-Slot Batch Decode Scaling on Qwen4-35B-A3B across 64K, 128K, and 256K Contexts" width="100%">
</p>

- **Live L4 (`sm_89`, `Qwen2.5-1.5B` `B=32, L=2048`):** all 4 ManifoldKV formats (`5b`, `4b`, `2b`, `S4D-2b`) beat BF16 FlashAttention-2 in vLLM (`+2.0%`–`+18.2%` decode, `3.02×`–`6.84×` KV pool) and BF16 FlashInfer in SGLang (`+1.4%`–`+11.4%` decode, `2.95×`–`6.67×` KV pool) with exact greedy match.
- **Live 35B MoE 256K Multi-Slot Scaling (`Qwen4-35B-A3B` in `xe-serve` on single 30.3 GiB Arc Pro B70):** `manifold_2b` reaches **`336.8 tok/s` (`11.2×` BF16, `B_max=10`)**, `manifold_4b` reaches **`250.9 tok/s` (`8.3×`, `B_max=6`)**, and `manifold_5b` reaches **`213.3 tok/s` (`7.1×`)**, beating both `int8` (`210.9`) and `int4` (`199.6`).

<details>
<summary><b>Detailed Tables: Live vLLM & SGLang Serving (L4), 35B MoE 64K–256K Batch Scaling (xe-serve), & Upstream Engine PRs</b></summary>

#### Live End-to-End Serving (`Qwen2.5-1.5B`, `B=32, L=2048, +64`, NVIDIA L4 `sm_89`)

| `kv_cache_dtype` | vLLM KV Pool | vLLM Decode (`32×64`) | vLLM vs BF16 FA2 | SGLang KV Pool | SGLang Decode (`32×64`) | SGLang vs FlashInfer | Greedy `17*23` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `auto` (BF16) | `561K` (`1.00×`) | `24.24 ms/st` (`1,320 t/s`) | `1.00×` | `539K` (`1.00×`) | `22.99 ms/st` (`1,392 t/s`) | `1.00×` | `391` |
| **`manifold_5b5b_fp16`** | **`1.70M` (`3.02×`)** | **`23.66 ms/st` (`1,352 t/s`)** | **`+2.4%`** | **`1.59M` (`2.95×`)** | **`22.67 ms/st` (`1,412 t/s`)** | **`+1.4%`** | Exact match |
| **`manifold_4b4b`** | **`2.08M` (`3.71×`)** | **`20.51 ms/st` (`1,560 t/s`)** | **`+18.2%`** | **`1.95M` (`3.62×`)** | **`21.73 ms/st` (`1,473 t/s`)** | **`+5.8%`** | Exact match |
| **`manifold_2b2b`** | **`3.84M` (`6.84×`)** | **`22.79 ms/st` (`1,404 t/s`)** | **`+6.4%`** | **`3.60M` (`6.67×`)** | **`20.63 ms/st` (`1,551 t/s`)** | **`+11.4%`** | Exact match |
| **`manifold_s4d_2b2b`** | **`3.84M` (`6.84×`)** | **`23.77 ms/st` (`1,346 t/s`)** | **`+2.0%`** | **`3.60M` (`6.67×`)** | **`22.43 ms/st` (`1,426 t/s`)** | **`+2.5%`** | Exact match |

#### Live 35B MoE Multi-Slot Long-Context Batch Scaling (`Qwen4-35B-A3B` in `xe-serve`, 64K / 128K / 256K on 30.3 GiB Arc Pro B70)

| KV Quant Mode | 64K $B_{\max}$ | 64K Peak (`tok/s`) | 128K $B_{\max}$ | 128K Peak (`tok/s`) | 256K $B_{\max}$ | 256K Peak (`tok/s`) | 256K vs BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bf16` | `7` | `208.8` | `3` | `161.8` | `1` | `30.1` | `1.0×` |
| `int8` | `12` | `424.6` | `6` | `296.8` | `3` | `210.9` | `7.0×` |
| `int4` | `18` | `343.1` | `10` | `290.0` | `5` | `199.6` | `6.6×` |
| **`manifold_5b`** | **`16`** | **`384.9`** | **`9`** | **`305.3`** | **`5`** | **`213.3`** | **`7.1×`** (beats `int8`/`int4`) |
| **`manifold_4b`** | **`19`** | **`418.4`** | **`11`** | **`327.6`** | **`6`** | **`250.9`** | **`8.3×`** |
| **`manifold_3b`** | **`22`** | **`406.0`** | **`14`** | **`338.3`** | **`7`** | **`273.9`** | **`9.1×`** |
| **`manifold_2b`** | **`27`** | **`579.8`** | **`18`** | **`465.3`** | **`10`** | **`336.8`** | **`11.2×`** (`10×` concurrency) |

#### Upstream Inference Engine PRs (Rebased & Upgraded for ManifoldKV v4 / v5)

| Engine | PR / Issue | Formats & Hyper-Optimizations | Verified Hardware & Measured Results |
| :--- | :--- | :--- | :--- |
| **vLLM** | [vllm-project/vllm#72859](https://github.com/vllm-project/vllm/pull/72859) | In-tree V1 backend (`manifold_4b_s4d2b`, `s4d_2b2b`, `2b2b`, `4b4b`, `5b5b_fp16`), `P=16` APC Anchor-Pages, Dual-Band DC, 2-plane auto-demote, NoPE guard, `16 MiB` `profile_run()`-reserved chunk-and-merge FA2 slab, Gemma-4 auto-routing, FULL CUDA graphs, `sm_89+` FP8-MMA | **`120/120` CUDA tests** (`MERGEABLE`, `DCO: SUCCESS`); **Live L4 (`sm_89`):** all modes beat BF16 FA2 (`+2.0%`–`+18.2%` decode, `3.02×`–`6.84×` pool); **Blackwell `sm_120`:** `T=16K, B=256`: `2b` `1.65 ms` (`1.67×`/FP8), `S4D` `1.86 ms` (`1.48×`), `4b` `2.27 ms` |
| **SGLang** | [sgl-project/sglang#56384](https://github.com/sgl-project/sglang/pull/56384) | RadixAttention backend (`manifold_4b_s4d2b`, `s4d_2b2b`, `2b2b`, `4b4b`, `5b5b_fp16`), `P=16` Anchor-Pages, Dual-Band DC, 2-plane auto-demote, NoPE guard, `in_capture` CG flush, pre-reserved `16 MiB` FA2 slab (`3.57–4.89×` chunked prefill), Gemma-4 routing, `sm_89+` FP8-MMA | **`18/18` CUDA tests** (`MERGEABLE`); **Live L4 (`sm_89`):** all modes beat BF16 FlashInfer (`+1.4%`–`+11.4%` decode, `2.95×`–`6.67×` pool); **Blackwell `sm_120`:** `S4D` `1.84 ms` (`1.49×`/FP8; `1.56 ms` prefetch), `4b` `2.23 ms` |
| **xe-serve** | [SergiioB/xe-serve#99](https://github.com/SergiioB/xe-serve/pull/99) *(merged)* · [#651](https://github.com/SergiioB/xe-serve/pull/651) *(v4/v5)* | `--kv-quant manifold_4b_s4d2b` & `manifold_s4d2b`, `S4D-2b++` 16-shape SWAR, online `P=16` Value-Coherence `c_b*`, NoPE guard, **0-SLM** 16-lane `intel_sub_group_shuffle` BF16 decoders, $G$-safe packed-BF16 SLM LUTs | **Intel Xe2 (`bmg_g21`/`bmg_g31` + SPIR-V):** **`67/67` + `50/50` `0`-spill `ocloc` kernels**; **live `Qwen4-35B-A3B` 256K:** `manifold_2b` **`336.8 tok/s` (`11.2×` BF16, `B_max=10`)**, `4b` **`250.9 tok/s` (`8.3×`)**, `5b` **`213.3 tok/s`** |
| **TensorFold** | [ashhart/TensorFold#7178](https://github.com/ashhart/TensorFold/pull/7178) ([RFC #7177](https://github.com/ashhart/TensorFold/issues/7177)) | `Format.manifold_4b_s4d2b` & `s4d_2b`, `S4D-2b++` 2-op SWAR FP8 LUT, `P=16` Anchor-Page & NoPE guard helpers, CUDA warp-register `WarpLutFp8<2..5>` & `WarpLutS4dFp8` (`14–40` regs) | **`nvcc` `sm_86`/`sm_89` (`0` spills across all 15 kernels, `pr_check` `0` errors):** `2b` `247.7`, `s4d_2b` `224.0`, `3b` `245.3`, `4b` `243.6`, **`5b` `242.9 GB/s`** (`26.09 dB` SQNR) |
| **llama.cpp** | [ggml-org/llama.cpp#34119](https://github.com/ggml-org/llama.cpp/pull/34119) | CPU-only `GGML_TYPE_MKV2`/`MKV4`, cosine-optimal radial scale + erasure-zeroing guard, vectorized `ggml_vec_dot_mkv{2,4}_f32` for **AVX-512**, **AVX2+FMA**, and **ARM64 NEON** (zero gathers) | **x86_64 AVX2+FMA:** **`10.91×`** `mkv2` / **`4.20×`** `mkv4`, `22/22` `test-backend-ops` + `test-quantize-fns` pass (`MERGEABLE`); **live CPU `LFM3-1.7B`:** `mkv4` `12.40 tok/s` (`>` `q8_0`) |
| **Strata** | [Niko1221/Strata#12683](https://github.com/Niko1221/Strata/pull/12683) *(supersedes [#8855](https://github.com/Niko1221/Strata/pull/8855))* | `--kv manifold_{2b,3b,4b,5b,4b_s4d2b}` (`S4D-2b++` 16-shape SWAR, Key erasure-zeroing guard, exact 4-token FP16 sinks, CUDA + SYCL) | CUDA `sm_86` `kv_manifold_test` + `kv_manifold_parity` (default/`LANECELL`/`PRE75`) + `conversation_*` (`5,465/5,465`) pass (`MERGEABLE`) |

</details>

### 3. Six-Model Rate–Distortion Pareto & Exclusive-GPU CUDA vLLM Serving (`180` Held-Out 8K Docs)

<p align="center">
  <img src="paper/figs/fig2_v2_pareto.png" alt="ManifoldKV 6-Model Bit-Exact Wire-Format Rate-Distortion Pareto" width="100%">
</p>

<p align="center">
  <img src="paper/figs/fig4_systems_fa2_vllm.png" alt="RTX 3060 CUDA vLLM Serving Throughput and Production Full-Vocab KL" width="100%">
</p>

- **46/48 mean-KL wins (45/48 Holm-significant)** at 2 bits (`76 B/head = 6.74×` @ `D=128`; `148 B/head = 6.92×` @ `D=256`, smaller than KIVI-2b's `80 B`) across 6 native-BF16 models (**4 dense Transformers** incl. 8B `Llama-3.1-8B` and `Qwen3-8B`, plus **2 hybrids** `LFM3-1.7B` and `Qwen3.5-4B`) against 8 zero-handicap baselines — including equal-byte unbiased `TQ+DC+CS+_nc`, MLSys'26 mixed-precision `Kitty` (`+16%` bytes), exact level-$\ell$ Lloyd–Max `PolarQuant+DC+CS`, and verbatim `cat538/SKVQ+CS`.
- **180/180 document sweep at 4 bits (`3.66×`):** beats OCP `MXFP4` (`3.76×`) and Blackwell `NVFP4` (`3.56×`) on every single document across all 6 models ($p = 1.9\times 10^{-9}$/model); **5-bit (`2.98×`) beats per-token-scaled `FP8` (`1.97×`) on 5/6 models** and rescues QKV-biased `Qwen2.5-1.5B` (where native vLLM `fp8` collapses to `KL = 1.685` and `2.20%` on `MATH-500`).
- **All three bit-widths (`2b`, `4b`, `5b`) beat BF16 FlashAttention-2 on 9/9 CUDA-graph shapes (`1.02×–2.32×`) and on every matched RTX 3060 serving batch (`gpu_mem=0.85`):** `manifold_5b5b_fp16` (`+5.0%–10.0%`, `163.2 tok/s`), `manifold_4b4b` (`+12.2%–21.6%`, `186.7 tok/s`, `2.64×` faster than `turboquant_4bit_nc`), and `manifold_2b2b` (`+16.2%–28.0%`, `199.8 tok/s` at `6.96×` capacity and `2.9×–7.3×` lower full-vocab KL than `kivi_2b2b`).
- **Zero-separate-VRAM `BlockPool`-backed tails (`85/85` CUDA + `85/85` XPU tests):** verified under `B=256` simultaneous + oversubscribed preemption stress at `gpu_mem=0.90` on a 34 GB Intel Arc Pro B70 (`734.1K` idle / `619.5K` net active tokens, zero OOMs, zero leaked blocks).

<details>
<summary><b>v2 Paper Archive Tables: 6-Model Rate–Distortion (n=180 docs), Downstream (MATH-500 / LongBench-8 / 13-Task RULER 32K), & RTX 3060 Serving</b></summary>

#### Six-Model Zero-Handicap 2-Bit & 4-Bit Rate–Distortion (Mean Forward KL, $n=30$ 8K docs/model)

| Model (Native BF16) | `TQ+CS` | `TQ+DC+_nc` | `KIVI` | `KVQ` | `Kitty` (+16% B) | `Polar+DC` | `SKVQ+CS` (cat538) | **MKV 2b** | `MXFP4` | `NVFP4` | **MKV 4b** | `FP8` | **MKV 5b** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Llama-3.1-8B` (dense) | .04748 | .01575 | .03336 | .01766 | .01948 | .04576 | .02466 | **.01517** | .01257 | .00551 | **.00145** | .00098 | **.00084** |
| `Qwen3-8B` (dense, QKN) | .11563 | .03330 | .05194 | .03565 | **.02189** | .06279 | .02988 | .02413 | .01963 | .00619 | **.00186** | .00114 | **.00101** |
| `Qwen3-4B` (dense, QKN) | .15133 | .03895 | .05540 | .03326 | **.02203** | .08165 | .03295 | .02754 | .02090 | .00678 | **.00201** | .00105 | **.00104** |
| `Qwen2.5-1.5B` (dense) | 4.631* | .02949 | .08504 | .03395 | .04294 | .06808 | .04344 | **.02911** | 5.976* | 7.898* | **.00232** | 4.608* | **.00126** |
| `LFM3-1.7B` (hybrid, QKN) | .02837 | .01490 | .03882 | .01756 | .02224 | .05154 | .02768 | **.01409** | .00629 | .00329 | **.00136** | .00084 | **.00082** |
| `Qwen3.5-4B` (hybrid, D=256) | .06511 | .04106 | .06809 | .06439 | .05586 | .07545 | .04555 | **.04005** | .01541 | .01001 | **.00568** | **.00239** | .00253 |

<sub>*Layer 0 static <code>k_proj.bias</code> (max = 316.0) collapses all uncentered quantizers (even at uniform <code>LAG=0</code>: FP8 3.68, MXFP4 8.22, NVFP4 7.03). Candidly, higher-byte mixed-precision <code>Kitty</code> (+16% KV bytes, 5.82× vs. MKV 2b's 6.74×) wins raw KL on QK-norm <code>Qwen3-4B/8B</code>, while MKV 2b beats <code>Kitty</code> at fewer bytes on 4/6 models ($p_{\text{Holm},8} = 1.5\times 10^{-8}$).</sub>

#### Production vLLM Downstream Benchmarks (`MATH-500`, 8-Task `LongBench`, Full 13-Task Official `RULER 32K`)

| vLLM KV Format | `Qwen3-4B` MATH-500 | `Qwen3-4B` LongBench-8 (TOST ±2pt) | `Llama-8B` MATH-500 | `Qwen2.5-1.5B` MATH-500 | `Qwen3-4B` 13-Task RULER 32K (`All13` / `NIAH8` / `mk3` / `vt`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `auto` (BF16) | 75.00% | 41.97 | 40.40% | 49.40% | 84.74% / 100.0% / 100% / 100% |
| `fp8` (E4M3) | 75.20% | 41.79 (✓) | **40.60%** | 2.20%* | — |
| `tq_4bit_nc+cs` | 74.60% | 39.36 (✗, $p=.0035$) | 38.60%† | 43.80%† | 84.36% / 99.4% / 95.0% / 100% |
| `kivi_2b2b` ($G=64$) | 69.80% ($p=.001$) | 39.98 (✗) | 33.60% ($p=.018$) | 32.80% ($p<10^{-12}$) | 78.49% / 92.0% / 65.0% / 82.5% |
| **`manifold_5b5b_fp16`** | 74.40% | **42.33** (✓, $p_{\text{TOST}}=4.9\times 10^{-9}$) | — | **52.40%** | — |
| **`manifold_4b4b`** | 74.40% | **42.26** (✓, $p_{\text{TOST}}=2.6\times 10^{-7}$) | 39.20% | 48.80% | **84.74%** / **100.0%** / **100%** / **100%** |
| **`manifold_2b2b`** | 72.80% | 40.85 (✗) | **39.00%** | **44.40%** | **84.11%** / **98.9%** / **100%** / **100%** |

<sub>†Stock <code>tq_4bit_nc</code> on non-QK-norm models. On full 13-task official RULER 32K ($n=260$/arm, strictly symmetric Holm), <code>manifold_4b4b</code> matches BF16 identically (<code>+0.00 pts</code>), and <code>manifold_2b2b</code> beats <code>kivi_2b2b</code> Holm-significantly on <code>All13</code> (<code>+5.62 pts</code>, $p_{\text{H2}}=3.9\times 10^{-4}$), <code>Ret12</code> (<code>+6.04 pts</code>), and <code>NIAH8</code> (<code>+6.88 pts</code>; <code>+35.0 pts</code> on dense-UUID <code>niah_mk3</code>, <code>+17.5 pts</code> on <code>vt</code>).</sub>

#### Exclusive-GPU CUDA vLLM Serving (`Qwen3-4B-Instruct-2507` W8A16, 12 GB RTX 3060, `gpu_mem=0.85`)

| vLLM KV Format (@16 seqs) | KV Tokens | Cap. Ratio | $B=1, 16\text{K}$ (tok/s) | $B=2, 8\text{K}$ | $B=4, 8\text{K}$ | $B=8, 8\text{K}$ | $B=8, 12\text{K}$ | $B=8, 16\text{K}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `auto` (FA2 BF16) | 33,840 | 1.00× | 41.7 | 80.1 | 114.1 | OOM | OOM | OOM |
| `turboquant_4bit_nc` | 104,160 | 3.08× | 24.4 | 49.1 | 53.5 | 70.6 | 48.8 | OOM |
| `turboquant_3bit_nc` | 125,088 | 3.70× | 22.4 | 44.7 | 54.1 | 59.4 | 40.8 | OOM |
| `kivi_2b2b` (fused) | 223,744 | 6.61× | **50.1** | **94.3** | **146.5** | 199.6 | **155.2** | **127.6** |
| **`manifold_5b5b_fp16`** | 104,000 | 3.07× | 44.3 | 84.1 | 125.5 | 163.2 | 122.2 | OOM |
| **`manifold_4b4b`** | 127,872 | 3.78× | 47.5 | 89.9 | 138.7 | 186.7 | 142.2 | OOM |
| **`manifold_2b2b`** | **235,392** | **6.96×*** | 48.6 | 93.1 | 146.0 | **199.8** | 154.4 | 125.9 |

<sub>*Under identical <code>gpu_mem=0.85</code>, vLLM's <code>profile_run()</code> allocates 4.80 GiB of physical KV blocks to <code>manifold_*</code> / <code>kivi_2b2b</code> (<code>block_size=64</code>) vs. 4.65 GiB (−3.1%) to <code>auto</code> (<code>block_size=16</code>); normalized to equal physical KV bytes, realized compression matches the exact wire-format ratios (<code>6.74× / 3.66× / 2.98×</code> and <code>6.40×</code> for <code>kivi_2b2b</code>).</sub>

</details>

---

## Method Details & Ablations

<p align="center">
  <img src="paper/figs/fig1_method_manifold.png" alt="ManifoldKV Method Overview and Bit-Exact Pipeline" width="100%">
</p>

1. **Sub-Block FP16 Rotated DC Centering + 0-Byte Sign-Bit Gate $g_t$:** Stores one FP16 rotated block mean $\tilde{\mu}_b$ per 64-token sub-block (`+4 B/head` at `D=128`), eliminating `Qwen2.5` FP8 ULP-16 bias collapse (`9.10×` lower offline KL, `123×` lower vLLM KL) and packing a per-token gate $g_t = \mathbf{1}[\|\tilde{x}_t - \tilde{\mu}_b\|_2^2 < \|\tilde{x}_t\|_2^2]$ into bit 15 of the positive FP16 scale (`-25.8%` to `-30.1%` KL on QK-norm `Qwen3` at 0 extra bytes).
2. **0-Byte Fused Post-RoPE Cauchy–Schwarz Geometry:** Folds $d_c^\star = \mathrm{clip}(\sqrt{\bar{g}_{k,c}/\bar{g}_{q,c}}, 0.25, 4.0)$ once at model load into static $R_k = \mathrm{diag}(d^{\star-1})Q$ and $R_q = \mathrm{diag}(d^\star)Q$ with a single frozen Haar-orthogonal $Q \in O(D)$, preserving exact dot products for every RoPE angle and NoPE coordinate with zero per-token key unrotation and single-$Q^\top$ value decode.
3. **Parameter-Free Key-$s_t^\star$ Refinement + Coherence-Aware Value-OLS:** Uses finite-$D$ projection scaling $s_t^\star = \|y_t\|_2^2 / \langle q_t, y_t\rangle$ on Keys and OLS on Values (mechanically verified in [lean/ManifoldKV.lean](lean/ManifoldKV.lean): $c^\star = (1 - \delta_b + \delta_b(\rho_\eta/\rho_V))^{-1}$).
4. **In-Tree vLLM v1 Backend:** Fused Triton sub-block DC scatter, L1-cached FP16 codebook-gather split-K decode with fused Split-K combine, exact BF16 sinks `0–3`, and zero-separate-VRAM `BlockPool`-backed 64-token BF16 tail slots (wired through both V1 CUDA and V2 XPU runners with full preemption safety).

<p align="center">
  <img src="paper/figs/fig3_v2_ablations_theory.png" alt="Bit-Exact Wire-Format Ablations and 8B Baselines" width="100%">
</p>

---

## Running Tests, Lean Proofs & Benchmarks

See [scripts/README.md](scripts/README.md) for the full index of reproduction scripts, CLI flags, and optional dataset environment variables (`--device auto` auto-detects `cuda -> xpu -> cpu`).

```bash
# 1. Automated package, codec, Triton-parity, v4/v5 & vLLM plugin tests (176 CUDA + 18 CPU wiring)
pytest -q tests/test_vllm_plugin_ops.py tests/test_v4_vllm.py tests/test_v4_codec.py tests/test_v4_prod_wiring.py

# 2. Mechanically verify all 13 theorems (2,136 lines, 0 sorrys) in Lean 4
cd lean && lake build

# 3. Reproduce offline rate-distortion, RTX 3060 serving, 13-task RULER 32K, & figures
python scripts/eval_round8_skvq_and_abl.py --device auto
python scripts/bench_vllm_cuda_qwen3_4b_rtx3060.py --gpu-mem 0.85 --max-num-seqs 16
python scripts/eval_ruler13_vllm_r8.py --model Qwen/Qwen3-4B-Instruct-2507 --kv-dtype manifold_2b2b --ctx-len 32768 --out results/ruler13_2b2b.json
python scripts/make_figures_v2.py
```

---

## Repository Layout

```text
manifold-kv/
├── pyproject.toml            # distribution `manifold-kv`, console script, vLLM general plugin
├── manifold_kv/              # pip-installable package (v2–v5 codecs, Triton/Hopper kernels, vLLM plugin)
│   ├── layout.py             # 12 PRESETS, byte layout / bit packing (B=64 & P=16 Anchor-Page)
│   ├── codec.py              # encode / decode / Dual-Band DC / Value-Coherence / 2-plane Nested
│   ├── lattice.py            # algebraic E8 Voronoi & S4D-2b / S4D-2b++ 16-shape SWAR codecs
│   ├── kernels.py            # fused Triton store/unpack/split-K decode + PyTorch fallbacks
│   ├── kernels_hopper.py     # sm_89+ / sm_90 / sm_120 FP8-MMA decode kernels
│   ├── conformance.py        # 150 SHA-256 golden cross-engine conformance vectors
│   ├── plugin.py             # registers manifold_* as vLLM kv_cache_dtypes
│   ├── vllm_backend.py       # vLLM V1 page geometry & metadata helpers
│   ├── vllm_attn_backend.py  # full vLLM V1 attention backend (FULL CGs, auto-demote, 0 B 1M-ctx)
│   ├── vllm_ops.py           # cached rotations, absorbed R_v, Triton P=16 store & tail flush ops
│   └── serve.py              # `manifold-kv-serve` CLI launcher
├── tests/                    # codec, lattice, conformance, Hopper, v4/v5 & vLLM plugin tests
├── paper/
│   ├── main.pdf              # Full technical paper (v1–v3 + proofs)
│   ├── main.tex              # LaTeX source & refs.bib
│   └── figs/                 # Publication PDF & PNG figures (Figs. 1–8)
├── lean/
│   └── ManifoldKV.lean       # 13 machine-checked Lean 4 theorems (2,136 lines, 0 sorrys)
├── scripts/                  # Offline eval, vLLM serving, 13-task RULER, & figure scripts (see scripts/README.md)
├── results/                  # Reproducible JSON benchmark outputs & conformance vectors
└── LICENSE                   # Apache-2.0
```

---

## Citation

```bibtex
@misc{albers2026manifoldkv,
  title  = {ManifoldKV: Training-Free 2--5 Bit KV-Cache Compression via Gated FP16 Block DC Centering and Cauchy--Schwarz Geometry},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/manifold-kv}
}
```
