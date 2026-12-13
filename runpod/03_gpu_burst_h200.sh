#!/usr/bin/env bash
# Stage 3 (1x H200 141GB Burst — ~25-40 min total, ~$2.20-$3.50):
# Evaluates 80B-125B flagship open-weight coding models (Qwen3-Coder-Next, gpt-oss-120b, Devstral-2-123B)
# with optional parallel Test-Time Scaling (--parallel-n 4 for S* / CodeMonkeys Best-of-4).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x /usr/local/bin/python ]]; then PY="/usr/local/bin/python"; else PY="$(command -v python3)"; fi
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export HF_HOME="/tmp/hf_cache"
export HF_HUB_CACHE="/tmp/hf_cache/hub"
export HF_HUB_ENABLE_HF_TRANSFER=1

TURN="${1:-1}"
PARALLEL_N="${2:-1}"
PROMPTS="${3:-${ROOT_DIR}/data/prompts_turn1_all.jsonl}"
AUTO_STOP="${4:-0}"
MAX_BUDGET="${5:-4.50}"

echo "=== [H200 141GB] Giant Open-Weight Burst (Turn=${TURN}, Parallel-N=${PARALLEL_N}, cap=\$${MAX_BUDGET}) ==="
"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --tier tier_h200_80b_125b \
  --prompts "${PROMPTS}" \
  --out-dir "${ROOT_DIR}/results/raw" \
  --turn "${TURN}" \
  --parallel-n "${PARALLEL_N}" \
  --hourly-rate-usd 5.29 \
  --max-budget-usd "${MAX_BUDGET}" \
  --cache-dir "${HF_HOME}" \
  --cleanup-cache

if [[ "${AUTO_STOP}" == "1" ]]; then
  bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min 15
fi
