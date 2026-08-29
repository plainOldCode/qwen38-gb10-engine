ARG BASE_IMAGE=qwen38-flashnext-dspark:local
FROM ${BASE_IMAGE}

ARG ENGINE_VERSION=0.1.0
LABEL org.opencontainers.image.title="qwen38-gb10-engine"
LABEL org.opencontainers.image.version="${ENGINE_VERSION}"
LABEL org.opencontainers.image.source="local:qwen38-gb10-engine"
LABEL ai.q38.engine.profile_contract="native-262144-fp8-first"
LABEL ai.q38.engine.vendor_manifest="vendor/manifest.json"

COPY engine /opt/q38-engine/engine
COPY evals /opt/q38-engine/evals
COPY kernels /opt/q38-engine/kernels
COPY runtime /opt/q38-engine/runtime
COPY patches /opt/q38-engine/patches
COPY vendor /opt/q38-engine/vendor
COPY profiles /opt/q38-engine/profiles

ENV PYTHONPATH=/opt/q38-engine
ENV Q38_ENGINE_ROOT=/opt/q38-engine

RUN python3 -m compileall -q /opt/q38-engine/engine /opt/q38-engine/runtime /opt/q38-engine/patches \
    && python3 -m engine.q38_gb10.cli --help >/dev/null \
    && python3 /opt/q38-engine/patches/apply.py --source-root /sgl-workspace/sglang --json \
       > /opt/q38-engine/vendor/patch-verification.json
