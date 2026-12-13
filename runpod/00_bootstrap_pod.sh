#!/usr/bin/env bash
# Fast Pod Bootstrap for standard RunPod PyTorch / vLLM templates (Ubuntu 22.04 & 24.04).
# Guarantees latest vLLM + transformers with `qwen4_moe` (Dec 2026 Qwen4-35B-A3B) support!
set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER=1
export PIP_NO_CACHE_DIR=1

if [[ -x /usr/local/bin/python ]]; then
  PY="/usr/local/bin/python"
else
  PY="$(command -v python3)"
fi
echo "=== [Bootstrap] Using Python: ${PY} ($(${PY} --version)) ==="

if ! command -v uv >/dev/null 2>&1; then
  "${PY}" -m pip install -q --break-system-packages uv 2>/dev/null || "${PY}" -m pip install -q uv
fi
INSTALLER="uv pip install --system --break-system-packages --python ${PY}"

echo "=== [Bootstrap] Installing/upgrading vLLM + transformers + tiktoken + fast-align packages ==="
${INSTALLER} --upgrade vllm transformers tiktoken hf_transfer peft trl datasets bitsandbytes accelerate liger-kernel pytest

# Verify `Qwen4MoeForConditionalGeneration` is natively registered in vLLM (>=0.36 / nightly);
# PyPI v0.35.0 lacks this mapping and falls back to broken Qwen4VLProcessor.
if ! "${PY}" -c "from vllm.model_executor.models.registry import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()" 2>/dev/null; then
  echo "=== [Bootstrap] Resolving latest vLLM nightly x86_64 wheel for native Qwen4Moe support ==="
  NIGHTLY_WHL="$("${PY}" -c '
import urllib.request, re
from urllib.parse import urljoin
html = urllib.request.urlopen("https://wheels.vllm.ai/nightly/vllm/", timeout=20).read().decode("utf-8", errors="replace")
m = re.search(r"href=\"([^\"]*x86_64\.whl)\"", html)
assert m, "No x86_64 nightly wheel found"
print(urljoin("https://wheels.vllm.ai/nightly/vllm/", m.group(1)))
')"
  echo "=== [Bootstrap] Installing vLLM nightly wheel (fast swap, preserving torch/flashinfer): ${NIGHTLY_WHL} ==="
  uv pip uninstall --system --break-system-packages --python "${PY}" vllm || true
  ${INSTALLER} --no-deps "${NIGHTLY_WHL}"
fi

# Verify `qwen4_moe` architecture is recognized; if PyPI transformers lags, install latest main from GitHub
if ! "${PY}" -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" 2>/dev/null; then
  echo "=== [Bootstrap] Installing transformers main from GitHub for qwen4_moe support ==="
  ${INSTALLER} --upgrade "git+https://github.com/huggingface/transformers.git"
fi

# Preload FlashInfer prebuilt kernels (optional, speeds up first Qwen4 startup on Hopper/Blackwell)
if command -v flashinfer >/dev/null 2>&1; then
  flashinfer download-kernels || true
fi

# Auto-install NVIDIA cuda-compat-13-0 if host driver is 12.x while torch is cu130 (Datacenter A100/H100)
if ! "${PY}" -c "import torch; assert torch.cuda.is_available(); torch.cuda.get_device_name(0)" 2>/dev/null; then
  echo "=== [Bootstrap] Host driver < torch CUDA runtime; installing NVIDIA cuda-compat-13-0 ==="
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cuda-compat-13-0 || true
  if [[ -d /usr/local/cuda-13.0/compat ]]; then
    echo "/usr/local/cuda-13.0/compat" > /etc/ld.so.conf.d/00-cuda-compat-13.conf
    ldconfig
    export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat:${LD_LIBRARY_PATH:-}"
  fi
fi

echo "=== [Bootstrap] Checking GPU, versions & Qwen4 native vLLM support ==="
"${PY}" - <<'PY'
import torch, transformers, peft, trl, vllm, tiktoken
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
print("CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count(), "| GPU0:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("vLLM:", vllm.__version__, "| transformers:", transformers.__version__, "| qwen4_moe:", "qwen4_moe" in CONFIG_MAPPING, "| vLLM_Qwen4Moe:", "Qwen4MoeForConditionalGeneration" in archs)
PY
echo "=== [Bootstrap] READY! ==="
