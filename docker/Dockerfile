# CUDA 13.0 Toolkit (matches Azure A100 host driver 580.178.04 & vLLM cu130 wheels)
FROM nvidia/cuda:13.0.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/workspace \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="8.0" \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    HF_HOME=/workspace/.cache/huggingface \
    TRITON_CACHE_DIR=/workspace/.cache/triton \
    TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions \
    PYTHONPATH=/workspace/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    build-essential \
    ninja-build \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install uv and provision an isolated Python 3.11 runtime (world-readable in /opt/python for non-root UIDs)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
RUN uv venv /opt/venv --python 3.11 --seed
ENV PATH="/opt/venv/bin:${CUDA_HOME}/bin:${PATH}" \
    VIRTUAL_ENV="/opt/venv"

# Solve Unsloth (Ampere SM80 CUDA 13.0) + vLLM (>=0.34) + PyTorch 2.14.0+cu130 + TRL cleanly
RUN uv pip install --torch-backend=cu130 \
    "torch==2.14.0" \
    "unsloth[cu130-ampere-torch2140]" \
    "vllm>=0.34.0" \
    "trl>=0.18.2,<=1.19.0" \
    "transformers<=5.18.0" \
    peft \
    accelerate \
    bitsandbytes \
    datasets

# KernelBench-Verified runtime + local verifier/eval tooling (preserving resolved torch/triton)
RUN uv pip install \
    pydra-config \
    einops \
    ninja \
    pytest \
    python-dotenv \
    openai \
    anthropic \
    google-genai \
    tqdm \
    packaging \
    pyyaml \
    && chmod -R a+rX /opt/python /opt/venv \
    && su -s /bin/sh nobody -c '/opt/venv/bin/python3 -c "import torch, triton, transformers, trl, vllm, pytest; print(\"CUDA_VER:\", torch.version.cuda, \"TORCH:\", torch.__version__, \"VLLM:\", vllm.__version__)"'

WORKDIR /workspace
CMD ["python3", "-c", "import torch, triton, transformers, trl, vllm, unsloth; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"]
