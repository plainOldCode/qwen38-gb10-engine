ARG BASE_IMAGE=qwen38-flashnext-dspark:local
FROM ${BASE_IMAGE}

ARG ENGINE_VERSION=0.1.0
LABEL org.opencontainers.image.title="qwen38-gb10-engine"
LABEL org.opencontainers.image.version="${ENGINE_VERSION}"
LABEL org.opencontainers.image.source="local:qwen38-gb10-engine"
LABEL ai.q38.engine.profile_contract="native-262144-fp8-first"
LABEL ai.q38.engine.vendor_manifest="vendor/manifest.json"
LABEL ai.q38.engine.model_snapshot="7b719225242aacd3dbd3f9407468c2ee9a9d2594"
LABEL ai.q38.engine.target_kv="fp8_e4m3"
LABEL ai.q38.engine.clock_mhz="2000"
LABEL ai.q38.engine.nccl_runtime="2.30.7"

COPY engine /opt/q38-engine/engine
COPY evals /opt/q38-engine/evals
COPY kernels /opt/q38-engine/kernels
COPY runtime /opt/q38-engine/runtime
COPY patches /opt/q38-engine/patches
COPY vendor /opt/q38-engine/vendor
COPY profiles /opt/q38-engine/profiles
COPY scripts /opt/q38-engine/scripts
COPY tests /opt/q38-engine/tests

ENV PYTHONPATH=/opt/q38-engine
ENV Q38_ENGINE_ROOT=/opt/q38-engine

RUN python3 -m compileall -q /opt/q38-engine/engine /opt/q38-engine/evals /opt/q38-engine/kernels /opt/q38-engine/runtime /opt/q38-engine/patches /opt/q38-engine/vendor /opt/q38-engine/scripts /opt/q38-engine/tests \
    && python3 -m engine.q38_gb10.cli --help >/dev/null \
    && python3 -m unittest discover -s /opt/q38-engine/tests >/dev/null \
    && python3 /opt/q38-engine/patches/sanitize_metrics.py --source-root /sgl-workspace/sglang \
       --output /opt/q38-engine/vendor/metrics-sanitizer-verification.json \
    && python3 /opt/q38-engine/patches/install_kda.py --source-root /sgl-workspace/sglang \
       > /opt/q38-engine/vendor/kda-overlay-verification.txt \
    && python3 /opt/q38-engine/patches/apply_runtime.py --source-root /sgl-workspace/sglang --json \
       > /opt/q38-engine/vendor/runtime-patch-verification.json \
    && python3 /opt/q38-engine/patches/apply.py --source-root /sgl-workspace/sglang --json \
       > /opt/q38-engine/vendor/patch-verification.json
