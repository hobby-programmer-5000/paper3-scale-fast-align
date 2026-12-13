#!/usr/bin/env bash
# Burst 4 Final Alignment Closure (STRICT 32-min Hard Cap <= $1.72 max on 1x H100 NVL):
#   Part 1: Q25_14B SFT -> Zero-Merge Q-DRPO (precompute_ref=True) + Conservative ORPO (lr=1e-5, LoRA+ 2x) + 2x vLLM LoRA Eval
#   Part 2: Q25_32B SFT (NF4) -> 32B NF4 Snap-Back Diagnostic (completes 3B -> 14B -> 32B scaling law!)
#   Part 3: Qwen4 Security Fine-Tunes (Cyber-Frost & Qwen4-Cyber) effort=off on RealCVE-25 (completes 3x2 symmetric matrix!)
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x /usr/local/bin/python ]]; then PY="/usr/local/bin/python"; else PY="$(command -v python3)"; fi
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export HF_HOME="/tmp/hf_cache"
export HF_HUB_CACHE="/tmp/hf_cache/hub"
export HF_HUB_ENABLE_HF_TRANSFER=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
[[ -d /usr/local/cuda-13.0/compat ]] && export LD_LIBRARY_PATH="/usr/local/cuda-13.0/compat:${LD_LIBRARY_PATH:-}"

mkdir -p /tmp/hf_cache /workspace/.cache "${ROOT_DIR}/results/raw"
if [[ -d /workspace/.cache/huggingface && ! -L /workspace/.cache/huggingface ]]; then
  rm -rf /workspace/.cache/huggingface
fi
[[ ! -L /workspace/.cache/huggingface ]] && ln -s /tmp/hf_cache /workspace/.cache/huggingface

HOURLY_RATE="3.22"
HARD_TIMEOUT_MIN="30"
GRACE_MIN="5"
AUTO_TERMINATE="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hourly-rate) HOURLY_RATE="$2"; shift 2 ;;
    --hard-timeout-min) HARD_TIMEOUT_MIN="$2"; shift 2 ;;
    --grace-min) GRACE_MIN="$2"; shift 2 ;;
    --auto-terminate) AUTO_TERMINATE="1"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

WATCHDOG_PID=""
if [[ "${AUTO_TERMINATE}" == "1" ]]; then
  (
    sleep $(( HARD_TIMEOUT_MIN * 60 ))
    echo "[burst4-watchdog] STRICT HARD CAP (${HARD_TIMEOUT_MIN}m) reached! Harvesting & terminating Pod NOW."
    bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min 3
  ) &
  WATCHDOG_PID=$!
  trap '[[ -n "${WATCHDOG_PID}" ]] && kill "${WATCHDOG_PID}" 2>/dev/null || true; bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min "${GRACE_MIN}"' EXIT
fi

purge_hf_cache() {
  rm -rf /tmp/hf_cache/models--* /tmp/hf_cache/hub/models--* /tmp/hf_cache/blobs/* /tmp/hf_cache/hub/blobs/* /tmp/hf_cache/xet 2>/dev/null || true
  df -h / | tail -n 1
}

echo "================ [BURST 4 / PART 1] Q25_14B: Zero-Merge Q-DRPO vs Conservative ORPO (lr=1e-5, LoRA+ 2x) ================"
M14="Qwen/Qwen2.5-Coder-14B-Instruct"

# 1a. Stage-1 SFT (NF4, 1 epoch)
"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_14B_sft_stage1" --algo sft_stage1 --base-model "${M14}" \
  --dataset "${ROOT_DIR}/data/train_sft_264.jsonl" \
  --epochs 1 --lr 1e-4 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 --init-method gaussian \
  --batch-size 4 --grad-accum 4 --max-length 1024 --load-in-4bit --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_14B sft_stage1 failed"

# 1b. Zero-Merge Cloned-Ref Q-DRPO (precompute_ref_log_probs=True, NF4, conservative lr=2e-5, LoRA+ 2x)
if [[ -f "${ROOT_DIR}/models/Q25_14B_sft_stage1/adapter_config.json" ]]; then
  "${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
    --run-name "Q25_14B_QDRPO_FAST" --algo qdrpo_cloned --base-model "${M14}" \
    --stage1-adapter "${ROOT_DIR}/models/Q25_14B_sft_stage1" \
    --dataset "${ROOT_DIR}/data/train_pref_121.jsonl" \
    --epochs 2 --lr 2e-5 --beta 2.0 --sft-weight 0.2 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 2.0 --init-method gaussian \
    --batch-size 2 --grad-accum 4 --max-length 1024 --load-in-4bit --grad-checkpointing \
    --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_14B_QDRPO_FAST failed"
fi

# 1c. Conservative 1-Stage ORPO (BF16, lr=1e-5, LoRA+ 2x, PiSSA, Liger — tests overfitting fix!)
"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_14B_ORPO_SAFE" --algo orpo --base-model "${M14}" \
  --dataset "${ROOT_DIR}/data/train_pref_121.jsonl" \
  --epochs 2 --lr 1e-5 --beta 0.1 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 2.0 --init-method pissa_niter_4 \
  --batch-size 2 --grad-accum 4 --max-length 1024 --use-liger --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_14B_ORPO_SAFE failed"

# 1d. vLLM Native LoRA Evaluations (only if adapter_config.json exists!)
if [[ -f "${ROOT_DIR}/models/Q25_14B_QDRPO_FAST/adapter_config.json" ]]; then
  "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
    --model-id "${M14}" --tag "Q25_14B_QDRPO_FAST" \
    --adapter-path "${ROOT_DIR}/models/Q25_14B_QDRPO_FAST" \
    --dtype bfloat16 --max-model-len 16384 \
    --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
    --cache-dir "${HF_HOME}" --no-prefetch || echo "[WARN] eval Q25_14B_QDRPO_FAST failed"
fi

if [[ -f "${ROOT_DIR}/models/Q25_14B_ORPO_SAFE/adapter_config.json" ]]; then
  "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
    --model-id "${M14}" --tag "Q25_14B_ORPO_SAFE" \
    --adapter-path "${ROOT_DIR}/models/Q25_14B_ORPO_SAFE" \
    --dtype bfloat16 --max-model-len 16384 \
    --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
    --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] eval Q25_14B_ORPO_SAFE failed"
fi
purge_hf_cache

echo "================ [BURST 4 / PART 2] Q25_32B NF4 Snap-Back Scaling Law (3B -> 14B -> 32B) ================"
M32="Qwen/Qwen2.5-Coder-32B-Instruct"

"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_32B_sft_stage1" --algo sft_stage1 --base-model "${M32}" \
  --dataset "${ROOT_DIR}/data/train_sft_264.jsonl" \
  --epochs 1 --lr 1e-4 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 --init-method gaussian \
  --batch-size 2 --grad-accum 8 --max-length 1024 --load-in-4bit --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_32B sft_stage1 failed"

if [[ -f "${ROOT_DIR}/models/Q25_32B_sft_stage1/adapter_config.json" ]]; then
  "${PY}" "${ROOT_DIR}/src/train/diagnose_nf4_scale.py" \
    --base-model "${M32}" --adapter-dir "${ROOT_DIR}/models/Q25_32B_sft_stage1" \
    --out "${ROOT_DIR}/results/nf4_snapback_32b.json" || echo "[WARN] 32B NF4 Snap-Back failed"
fi
purge_hf_cache

echo "================ [BURST 4 / PART 3] Qwen4 Security Fine-Tunes effort=off Symmetric Control ================"
"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --model-id "Blackfrost-AI/Cyber-Frost-35B-FP8" --tag "SEC_CYBER_FROST_35B_FP8_EFF_OFF" \
  --dtype auto --max-model-len 24576 --language-model-only --use-token-ids --reasoning-effort off \
  --prompts "${ROOT_DIR}/data/prompts_realcve25_high.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
  --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] Cyber-Frost EFF_OFF failed"
purge_hf_cache

"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --model-id "sergiogmn/Qwen4-35B-A3B-Cyber-FP8" --tag "SEC_QWEN4_CYBER_35B_FP8_EFF_OFF" \
  --dtype auto --max-model-len 24576 --language-model-only --use-token-ids --reasoning-effort off \
  --prompts "${ROOT_DIR}/data/prompts_realcve25_high.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
  --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] Qwen4-Cyber EFF_OFF failed"
purge_hf_cache

echo "================ [BURST 4] ALL CLOSURE STAGES COMPLETE! ================"
