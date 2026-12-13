# Pre-baked Zero-Idle Docker image for Paper 3 (RunPod H100 / H200)
# Build once on local PC or GitHub Actions ($0 GPU cost) -> 15s cold-start on RunPod!
FROM vllm/vllm-openai:latest

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Native multi-language toolchains for offline RealCVE-30 + exec80 verification (Python, Node, Go, Rust, Java)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential pkg-config libssl-dev \
    nodejs npm golang-go default-jdk-headless \
    && rm -rf /var/lib/apt/lists/*

# Rust toolchain for unlocking Linux Rust 2026 CVEs (RealCVE-30)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

# Fast-alignment + kernel acceleration stack (ORPO, SimPO, LoRA+, PiSSA, Liger Kernel, BitsAndBytes, hf_transfer)
RUN pip install --upgrade \
    hf_transfer \
    peft \
    trl \
    datasets \
    bitsandbytes \
    accelerate \
    liger-kernel \
    pytest

WORKDIR /workspace/paper3-scale-fast-align
COPY . /workspace/paper3-scale-fast-align

ENTRYPOINT ["/bin/bash"]
