# syntax=docker/dockerfile:1.7
# Multi-target Dockerfile for GigaKV (out-of-tree vLLM V1 KV-cache compression plugin).
#
# Targets:
#   1. vllm-0.20.2  — Red Hat TurboQuant study baseline (vLLM v0.20.2 / commit 6ec9bbec3)
#        docker build --target vllm-0.20.2 -t ghcr.io/riceharvest/gigakv:vllm-0.20.2 .
#        # Optional exact commit wheel override:
#        docker build --target vllm-0.20.2 --build-arg INSTALL_VLLM_COMMIT=1 -t gigakv:vllm-0.20.2 .
#
#   2. vllm-0.36.0  — Pinned upstream vLLM v0.36.0 (alias: vllm-latest)
#        docker build --target vllm-0.36.0 -t ghcr.io/riceharvest/gigakv:vllm-0.36.0 .
#        docker build --target vllm-latest -t ghcr.io/riceharvest/gigakv:vllm-latest .
#
# Quickstart:
#   docker run --gpus all --ipc=host -p 8000:8000 -e GIGAKV_PROFILE=enterprise gigakv:vllm-0.36.0 \
#     Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_4b4b
#
# Benchmark repro (Red Hat suite — ALWAYS bind-mount results, figs, and HF cache!):
#   docker run --gpus all --ipc=host --rm \
#     -v "$PWD/results:/opt/gigakv/results" \
#     -v "$PWD/paper/figs:/opt/gigakv/paper/figs" \
#     -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
#     -e HF_TOKEN \
#     --entrypoint bash gigakv:vllm-0.20.2 /opt/gigakv/benchmarks/repro_redhat.sh

ARG VLLM_0202_BASE=vllm/vllm-openai:v0.20.2
ARG VLLM_0360_BASE=vllm/vllm-openai:v0.36.0
ARG VLLM_REDHAT_COMMIT=6ec9bbec384b14401f901af189754f7d8a6754e2
ARG GIGAKV_VER=0.5.4

# ---------------------------------------------------------------------------
# Target 1: vllm-0.20.2 (Red Hat TurboQuant parity & head-to-head baseline)
# ---------------------------------------------------------------------------
FROM ${VLLM_0202_BASE} AS vllm-0.20.2

ARG VLLM_REDHAT_COMMIT=6ec9bbec384b14401f901af189754f7d8a6754e2
ARG INSTALL_VLLM_COMMIT=0
ARG INSTALL_BENCH_DEPS=1
ARG GIGAKV_PIP_SOURCE=/opt/gigakv
ARG GIGAKV_VER=0.5.4

LABEL org.opencontainers.image.title="GigaKV (vLLM v0.20.2)" \
      org.opencontainers.image.description="GigaKV training-free 2-5 bit paged KV-cache compression plugin for stock vLLM v0.20.2 (Red Hat commit 6ec9bbec3)" \
      org.opencontainers.image.source="https://github.com/riceharvest/gigakv" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.gigakv.vllm_commit="${VLLM_REDHAT_COMMIT}"

WORKDIR /opt/gigakv
COPY . /opt/gigakv

RUN set -eux; \
    PY_BIN="$(command -v python3)"; \
    if command -v uv >/dev/null 2>&1; then \
        PIP_CMD="uv pip install --python ${PY_BIN}"; \
    else \
        PIP_CMD="${PY_BIN} -m pip install --no-cache-dir"; \
    fi; \
    if [ "${INSTALL_VLLM_COMMIT}" = "1" ]; then \
        ${PIP_CMD} --upgrade --pre \
            --index-url "https://wheels.vllm.ai/${VLLM_REDHAT_COMMIT}" \
            --extra-index-url "https://pypi.org/simple" \
            "vllm<0.21"; \
    fi; \
    if [ "${GIGAKV_PIP_SOURCE}" = "pypi" ]; then \
        ${PIP_CMD} --no-deps "gigakv==${GIGAKV_VER}"; \
    else \
        ${PIP_CMD} --no-deps "${GIGAKV_PIP_SOURCE}"; \
    fi; \
    if [ "${INSTALL_BENCH_DEPS}" = "1" ]; then \
        ${PIP_CMD} matplotlib datasets; \
    fi; \
    (cd /tmp && "${PY_BIN}" -c "import vllm, gigakv, manifold_kv; assert '/opt/gigakv/' not in gigakv.__file__, gigakv.__file__; r = gigakv.register(force=True); assert r.ok and 'giga_4b4b' in r.registered, r; print('GigaKV', gigakv.__version__, 'on vLLM', vllm.__version__)")

ENV VLLM_REDHAT_COMMIT=${VLLM_REDHAT_COMMIT}

# ---------------------------------------------------------------------------
# Target 2: vllm-0.36.0 (pinned upstream vLLM v0.36.0)
# ---------------------------------------------------------------------------
FROM ${VLLM_0360_BASE} AS vllm-0.36.0

ARG INSTALL_BENCH_DEPS=1
ARG GIGAKV_PIP_SOURCE=/opt/gigakv
ARG GIGAKV_VER=0.5.4

LABEL org.opencontainers.image.title="GigaKV (vLLM v0.36.0)" \
      org.opencontainers.image.description="GigaKV training-free 2-5 bit paged KV-cache compression plugin for stock vLLM v0.36.0" \
      org.opencontainers.image.source="https://github.com/riceharvest/gigakv" \
      org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /opt/gigakv
COPY . /opt/gigakv

RUN set -eux; \
    PY_BIN="$(command -v python3)"; \
    if command -v uv >/dev/null 2>&1; then \
        PIP_CMD="uv pip install --python ${PY_BIN}"; \
    else \
        PIP_CMD="${PY_BIN} -m pip install --no-cache-dir"; \
    fi; \
    if [ "${GIGAKV_PIP_SOURCE}" = "pypi" ]; then \
        ${PIP_CMD} --no-deps "gigakv==${GIGAKV_VER}"; \
    else \
        ${PIP_CMD} --no-deps "${GIGAKV_PIP_SOURCE}"; \
    fi; \
    if [ "${INSTALL_BENCH_DEPS}" = "1" ]; then \
        ${PIP_CMD} matplotlib datasets; \
    fi; \
    (cd /tmp && "${PY_BIN}" -c "import vllm, gigakv, manifold_kv; assert '/opt/gigakv/' not in gigakv.__file__, gigakv.__file__; r = gigakv.register(force=True); assert r.ok and 'giga_4b4b' in r.registered, r; print('GigaKV', gigakv.__version__, 'on vLLM', vllm.__version__)")

# ---------------------------------------------------------------------------
# Target 3: vllm-latest alias (points to pinned vllm-0.36.0)
# ---------------------------------------------------------------------------
FROM vllm-0.36.0 AS vllm-latest
