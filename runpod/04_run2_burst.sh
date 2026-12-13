#!/usr/bin/env bash
# Run 2 Sleep-Safe Burst Runner: Security-Specialized vs Dec-2026 Flagship Open Models
# Usage:
#   bash runpod/04_run2_burst.sh --tier tier_run2_a100_1x --tp 1 --hourly-rate 1.41 --max-budget-usd 3.50 --hard-timeout-min 90 --auto-terminate
#   bash runpod/04_run2_burst.sh --tier tier_run2_qwen4_2x --tp 2 --hourly-rate 2.82 --max-budget-usd 4.50 --hard-timeout-min 75 --no-prefetch --auto-terminate
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x /usr/local/bin/python ]]; then PY="/usr/local/bin/python"; else PY="$(command -v python3)"; fi
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export HF_HOME="/tmp/hf_cache"
export HF_HUB_CACHE="/tmp/hf_cache/hub"
export HF_HUB_ENABLE_HF_TRANSFER=1

# Ensure /workspace/.cache/huggingface points to /tmp/hf_cache so 30GB volume never fills
mkdir -p /tmp/hf_cache /workspace/.cache
if [[ -d /workspace/.cache/huggingface && ! -L /workspace/.cache/huggingface ]]; then
  rm -rf /workspace/.cache/huggingface
fi
[[ ! -L /workspace/.cache/huggingface ]] && ln -s /tmp/hf_cache /workspace/.cache/huggingface

TIER="tier_run2_a100_1x"
TP="1"
HOURLY_RATE="1.41"
MAX_BUDGET="3.50"
HARD_TIMEOUT_MIN="90"
GRACE_MIN="15"
AUTO_TERMINATE="0"
NO_PREFETCH=""
PROMPTS="${ROOT_DIR}/data/prompts_turn1_high_budget.jsonl"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --tp) TP="$2"; shift 2 ;;
    --hourly-rate) HOURLY_RATE="$2"; shift 2 ;;
    --max-budget-usd) MAX_BUDGET="$2"; shift 2 ;;
    --hard-timeout-min) HARD_TIMEOUT_MIN="$2"; shift 2 ;;
    --grace-min) GRACE_MIN="$2"; shift 2 ;;
    --prompts) PROMPTS="$2"; shift 2 ;;
    --no-prefetch) NO_PREFETCH="--no-prefetch"; shift ;;
    --auto-terminate) AUTO_TERMINATE="1"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

WATCHDOG_PID=""
if [[ "${AUTO_TERMINATE}" == "1" ]]; then
  (
    sleep $(( HARD_TIMEOUT_MIN * 60 ))
    echo "[run2-watchdog] Hard timeout (${HARD_TIMEOUT_MIN}m) reached! Triggering sleep-safe terminate."
    bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min 5
  ) &
  WATCHDOG_PID=$!
  trap '[[ -n "${WATCHDOG_PID}" ]] && kill "${WATCHDOG_PID}" 2>/dev/null || true; bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min "${GRACE_MIN}"' EXIT
fi

echo "=== [Run 2] Tier=${TIER} | TP=${TP} | Rate=\$${HOURLY_RATE}/hr | Cap=\$${MAX_BUDGET} ==="
"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --tier "${TIER}" \
  --tp "${TP}" \
  --prompts "${PROMPTS}" \
  --out-dir "${ROOT_DIR}/results/raw" \
  --turn 1 \
  --hourly-rate-usd "${HOURLY_RATE}" \
  --max-budget-usd "${MAX_BUDGET}" \
  --cache-dir "${HF_HOME}" \
  --cleanup-cache \
  ${NO_PREFETCH}

echo "=== [Run 2] Tier=${TIER} DONE! ==="
