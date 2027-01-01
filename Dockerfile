# syntax=docker/dockerfile:1.7
# Multi-target Dockerfile for GigaKV (out-of-tree vLLM V1 KV-cache compression plugin).
#
# Targets:
#   1. vllm-0.20.2  — Red Hat TurboQuant study baseline (vLLM v0.20.2 / commit 6ec9bbec3)
#        docker build --target vllm-0.20.2 -t ghcr.io/riceharvest/gigakv:vllm-0.20.2 .
#        # Optional exact commit wheel override:
#        docker build --target vllm-0.20.2 --build-arg INSTALL_VLLM_COMMIT=1 -t gigakv:vllm-0.20.2 .
#
#   2. vllm-latest  — Current upstream vLLM (v0.35+ / v0.36+)
#        docker build --target vllm-latest -t ghcr.io/riceharvest/gigakv:vllm-latest .
#
# Quickstart:
#   docker run --gpus all --ipc=host -p 8000:8000 gigakv:vllm-latest \
#     Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_4b4b
#
# Benchmark repro (Red Hat suite):
#   docker run --gpus all --ipc=host --entrypoint bash gigakv:vllm-0.20.2 \
#     /opt/gigakv/benchmarks/repro_redhat.sh

ARG VLLM_0202_BASE=vllm/vllm-openai:v0.20.2
ARG VLLM_LATEST_BASE=vllm/vllm-openai:latest
ARG VLLM_REDHAT_COMMIT=6ec9bbec384b14401f901af189754f7d8a6754e2

# ---------------------------------------------------------------------------
# Target 1: vllm-0.20.2 (Red Hat TurboQuant parity & head-to-head baseline)
# ---------------------------------------------------------------------------
FROM ${VLLM_0202_BASE} AS vllm-0.20.2

ARG VLLM_REDHAT_COMMIT=6ec9bbec384b14401f901af189754f7d8a6754e2
ARG INSTALL_VLLM_COMMIT=0
ARG GIGAKV_PIP_SOURCE=/opt/gigakv

LABEL org.opencontainers.image.title="GigaKV (vLLM v0.20.2)" \
      org.opencontainers.image.description="GigaKV training-free 2-5 bit paged KV-cache compression plugin for stock vLLM v0.20.2 (Red Hat commit 6ec9bbec3)" \
      org.opencontainers.image.source="https://github.com/riceharvest/gigakv" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.gigakv.vllm_commit="${VLLM_REDHAT_COMMIT}"

WORKDIR /opt/gigakv
COPY . /opt/gigakv

RUN set -eux; \
    if [ "${INSTALL_VLLM_COMMIT}" = "1" ]; then \
        pip install --no-cache-dir --upgrade --pre \
            --extra-index-url "https://wheels.vllm.ai/${VLLM_REDHAT_COMMIT}" \
            vllm; \
    fi; \
    if [ "${GIGAKV_PIP_SOURCE}" = "pypi" ]; then \
        pip install --no-cache-dir --no-deps "gigakv[vllm]==0.5.2"; \
    else \
        pip install --no-cache-dir --no-deps "${GIGAKV_PIP_SOURCE}[vllm]"; \
    fi; \
    python3 -c "import vllm, gigakv, manifold_kv; print('GigaKV', gigakv.__version__, 'on vLLM', vllm.__version__)"

ENV GIGAKV_PROFILE=enterprise \
    VLLM_REDHAT_COMMIT=${VLLM_REDHAT_COMMIT}

# ---------------------------------------------------------------------------
# Target 2: vllm-latest (upstream vLLM v0.35+)
# ---------------------------------------------------------------------------
FROM ${VLLM_LATEST_BASE} AS vllm-latest

ARG GIGAKV_PIP_SOURCE=/opt/gigakv

LABEL org.opencontainers.image.title="GigaKV (vLLM latest v0.35+)" \
      org.opencontainers.image.description="GigaKV training-free 2-5 bit paged KV-cache compression plugin for stock vLLM v0.35+" \
      org.opencontainers.image.source="https://github.com/riceharvest/gigakv" \
      org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /opt/gigakv
COPY . /opt/gigakv

RUN set -eux; \
    if [ "${GIGAKV_PIP_SOURCE}" = "pypi" ]; then \
        pip install --no-cache-dir --no-deps "gigakv[vllm]==0.5.2"; \
    else \
        pip install --no-cache-dir --no-deps "${GIGAKV_PIP_SOURCE}[vllm]"; \
    fi; \
    python3 -c "import vllm, gigakv, manifold_kv; print('GigaKV', gigakv.__version__, 'on vLLM', vllm.__version__)"

ENV GIGAKV_PROFILE=enterprise
