# Upstream Integration Status

## Recommended Path: Zero-Fork Out-of-Tree vLLM Plugin

The primary supported way to run GigaKV in production is the out-of-tree `vllm.general_plugins` package on stock vLLM (`>= 0.20.2`, tested on both `v0.20.2` and `v0.35+`):

```bash
pip install "gigakv[vllm]"
GIGAKV_PROFILE=enterprise vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_5b5b
```

No vLLM fork, source patch, or rebuild is required. vLLM maintainers actively prefer out-of-tree plugins for new KV-cache schemes until external adoption and large-scale serving benchmarks are established.

## Engine Integration Ledger

This table separates merged upstream code from open (unmerged) PRs and RFCs. Links reflect real upstream state rather than aspirational badges.

### Merged

| Engine | Reference | Status | Scope |
| :--- | :--- | :--- | :--- |
| **xe-serve** | [SergiioB/xe-serve#99](https://github.com/SergiioB/xe-serve/pull/99), [#651](https://github.com/SergiioB/xe-serve/pull/651) | **Merged** | Intel Xe2 (`bmg_g21`/`bmg_g31` + SPIR-V) backend; live 35B MoE 64K–256K multi-slot serving on Arc Pro B70. |

### Open RFC / PR (Unmerged)

| Engine | Reference | Status | Notes |
| :--- | :--- | :--- | :--- |
| **vLLM** | [vllm-project/vllm#72859](https://github.com/vllm-project/vllm/pull/72859) | **Open (unmerged)** | In-tree V1 backend draft. CI currently failing (`pre-run-check`); no maintainer review yet. Production users should use the zero-fork out-of-tree `gigakv` plugin above instead of building this branch. |
| **SGLang** | [sgl-project/sglang#56384](https://github.com/sgl-project/sglang/pull/56384) | **Open (unmerged)** | RadixAttention backend draft. CI currently failing (`pr-test-finish`); awaiting maintainer review. |
| **llama.cpp** | [ggml-org/llama.cpp#34119](https://github.com/ggml-org/llama.cpp/pull/34119) | **Open (unmerged)** | CPU-only `GGML_TYPE_MKV2`/`MKV4` (AVX-512, AVX2+FMA, ARM64 NEON). CI checks passing; awaiting maintainer review. |
| **Strata** | [Niko1221/Strata#12683](https://github.com/Niko1221/Strata/pull/12683) | **Open (unmerged)** | CUDA + SYCL backend draft. Currently has merge conflicts (`dirty`) and requires a rebase before review. |

## Backward Compatibility (Former `manifold-kv` Name)

This project was renamed from `manifold-kv` (ManifoldKV) to `gigakv` (GigaKV, `0.5.4`) prior to public launch to avoid colliding on arXiv and Google Scholar with Datta et al.'s KV-eviction paper (`arXiv:2602.08343`).

Existing integrations do not break:
- GitHub permanently redirects `riceharvest/manifold-kv` to `riceharvest/gigakv`.
- The `gigakv` package ships a thin `manifold_kv` Python compatibility shim re-exporting all submodules (`codec`, `plugin`, `vllm_ops`, `vllm_attn_backend`, etc.) and the `manifold-kv-serve` CLI alias.
- All `manifold_*` KV-cache dtype spellings (`manifold_4b4b`, `manifold_5b5b_fp16`, `manifold_2b2b`, etc.) map 1:1 to their `giga_*` equivalents.
