# Reproduction image for the qlearn paper experiments: everything except the Vivado / Vitis synthesis.
#
#   docker build -t qlearn-paper .
#   docker run --rm -it -v "$PWD/data:/work/data" -v "$PWD/results:/work/results" qlearn-paper \
#       bash run_all.sh download pilot gatemate-pilot plots
#
# Contents
#   /opt/qlh   Python 3.12 venv: qlearn, conifer (with its C++ headers), HGQ2, hls4ml, da4ml, plotting
#   /opt/qlk   Python 3.12 venv: qlearn, qkeras-v3, da4ml (HGQ2 ships its own `qkeras`, so it is a separate env)
#   OSS CAD Suite (Yosys, nextpnr-himbaechel with the GateMate device database, GHDL), plus Ubuntu's GHDL
#   g++ for conifer's bit-exact C++ emulation
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
# OSS CAD Suite nightly to install (https://github.com/YosysHQ/oss-cad-suite-build/releases), e.g. 2026-10-25
ARG OSS_CAD_DATE=2026-10-25
ARG TARGETARCH=amd64

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev build-essential git curl ca-certificates \
        ghdl nlohmann-json3-dev \
    && rm -rf /var/lib/apt/lists/*

# ---- open-source FPGA tools ---------------------------------------------------------------------------------
RUN set -eux; \
    case "$TARGETARCH" in amd64) a=linux-x64 ;; arm64) a=linux-arm64 ;; *) echo "unsupported arch $TARGETARCH"; exit 1 ;; esac; \
    d=$(echo "$OSS_CAD_DATE" | tr -d -); \
    curl -fsSL "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/${OSS_CAD_DATE}/oss-cad-suite-${a}-${d}.tgz" \
        | tar -xz -C /opt; \
    /opt/oss-cad-suite/bin/yosys -V; /opt/oss-cad-suite/bin/nextpnr-himbaechel --version || true
# OSS CAD Suite first; Ubuntu's GHDL stays as a fallback where the suite has none (arm64)
ENV PATH=/opt/oss-cad-suite/bin:$PATH

# ---- Python environments ----------------------------------------------------------------------------------
COPY requirements-qlh.txt requirements-qlk.txt /tmp/
RUN python3 -m venv /opt/qlh && /opt/qlh/bin/pip install --no-cache-dir -r /tmp/requirements-qlh.txt \
 && python3 -m venv /opt/qlk && /opt/qlk/bin/pip install --no-cache-dir -r /tmp/requirements-qlk.txt

# conifer's wheel lacks its git-submodule headers: Xilinx ap_types (shipped with hls4ml) and nlohmann/json
RUN set -eux; \
    c=$(/opt/qlh/bin/python -c "import conifer, os; print(os.path.dirname(conifer.__file__))"); \
    h=$(/opt/qlh/bin/python -c "import hls4ml, os; print(os.path.dirname(hls4ml.__file__))"); \
    mkdir -p "$c/external/json" "$c/external/ap_types"; \
    ln -sfn /usr/include "$c/external/json/include"; \
    ln -sfn "$h/templates/vivado/ap_types" "$c/external/ap_types/include"; \
    /opt/qlh/bin/python -c "from qlearn.ext.conifer import env_check; r = env_check(); print(r); assert r['ok']"

ENV QLH_PY=/opt/qlh/bin/python \
    QLK_PY=/opt/qlk/bin/python \
    KERAS_BACKEND=jax \
    QLEARN_PE_DATA=/work/data \
    QLEARN_PE_CACHE=/work/data/cache \
    MPLCONFIGDIR=/tmp/mpl

WORKDIR /work
COPY . /work
RUN bash run_all.sh check
CMD ["bash", "run_all.sh", "help"]
