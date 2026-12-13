#!/usr/bin/env bash
# Stage 2 (1x H100 80GB Burst): Zero-Idle Turn-1 Scaling + 3B->32B Proxy-Tuning + Fast Alignment.
# Usage:
#   bash runpod/02_gpu_burst_h100.sh --phase infer_t1      # ~16-20 min (~$0.65-$0.95)
#   bash runpod/02_gpu_burst_h100.sh --phase proxy         # ~5-8 min   (~$0.25-$0.40)
#   bash runpod/02_gpu_burst_h100.sh --phase fast_align    # ~25-35 min (~$1.00-$1.70)
#   bash runpod/02_gpu_burst_h100.sh --phase infer_t2      # ~10 min    (~$0.35-$0.50)
#   bash runpod/02_gpu_burst_h100.sh --phase all --auto-stop
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -x /usr/local/bin/python ]]; then PY="/usr/local/bin/python"; else PY="$(command -v python3)"; fi
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
# Force HF cache onto the 150GB container disk (/tmp), NEVER RunPod's 30GB /workspace volume!
export HF_HOME="/tmp/hf_cache"
export HF_HUB_CACHE="/tmp/hf_cache/hub"
export HF_HUB_ENABLE_HF_TRANSFER=1

PHASE="all"
HOURLY_RATE="1.99"
MAX_BUDGET="6.00"
AUTO_TERMINATE="0"
GRACE_MIN="15"
HARD_TIMEOUT_MIN="90"
CLEANUP_FLAG="--cleanup-cache"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --hourly-rate) HOURLY_RATE="$2"; shift 2 ;;
    --max-budget-usd) MAX_BUDGET="$2"; shift 2 ;;
    --auto-stop|--auto-terminate) AUTO_TERMINATE="1"; shift ;;
    --grace-min) GRACE_MIN="$2"; shift 2 ;;
    --hard-timeout-min) HARD_TIMEOUT_MIN="$2"; shift 2 ;;
    --keep-cache) CLEANUP_FLAG=""; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Background hard failsafe watchdog: NEVER burn through $15 even if process hangs or PC disconnects!
WATCHDOG_PID=""
if [[ "${AUTO_TERMINATE}" == "1" ]]; then
  (
    sleep $(( HARD_TIMEOUT_MIN * 60 ))
    echo "[H100-watchdog] Hard timeout (${HARD_TIMEOUT_MIN}m) reached! Triggering sleep-safe finalize & terminate."
    bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min 5
  ) &
  WATCHDOG_PID=$!
  trap '[[ -n "${WATCHDOG_PID}" ]] && kill "${WATCHDOG_PID}" 2>/dev/null || true; bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min "${GRACE_MIN}"' EXIT
fi

run_infer_t1() {
  echo "=== [H100] Burst 1: 8 Prosumer Models (14B-35B) Turn-1 (155 prompts, cap=\$${MAX_BUDGET}) ==="
  "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
    --tier tier_h100_14b_35b \
    --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" \
    --turn 1 \
    --hourly-rate-usd "${HOURLY_RATE}" \
    --max-budget-usd "${MAX_BUDGET}" \
    --cache-dir "${HF_HOME}" \
    ${CLEANUP_FLAG}
}

run_proxy() {
  echo "=== [H100] Zero-Training 3B Q-DRPO -> 32B Proxy-Tuning ==="
  "${PY}" "${ROOT_DIR}/src/infer/proxy_tuning_generate.py" \
    --tag PROXY_Q25_32B_BY_Q3_STACK \
    --large-model Qwen/Qwen2.5-Coder-32B-Instruct \
    --small-base-model Qwen/Qwen2.5-Coder-3B-Instruct \
    --small-adapter "${ROOT_DIR}/adapters/Q3_qdrpo_residual_stack" \
    --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" \
    --turn 1 \
    --alpha 1.0 \
    --batch-size 2 \
    --hourly-rate-usd "${HOURLY_RATE}"
}

run_fast_align() {
  echo "=== [H100] Fast Alignment: 1-Stage ORPO+LoRA++PiSSA+Liger vs SimPO vs Q-DRPO (14B & 27B/32B) ==="
  for PAIR in "Q25_14B|Qwen/Qwen2.5-Coder-14B-Instruct" "Q38_27B|Qwen/Qwen3.8-27B" "Q25_32B|Qwen/Qwen2.5-Coder-32B-Instruct"; do
    TAG="${PAIR%%|*}"
    MODEL="${PAIR##*|}"

    # 1) Monolithic 1-Stage ORPO + LoRA+ (16x) + PiSSA + Liger (ZERO Stage-1 SFT, ZERO NF4 merge!)
    "${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
      --run-name "${TAG}_orpo_loraplus_pissa" \
      --algo orpo \
      --base-model "${MODEL}" \
      --dataset "${ROOT_DIR}/data/train_pref_121.jsonl" \
      --epochs 2 --lr 5e-5 --beta 0.2 \
      --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 \
      --init-method pissa_niter_4 \
      --batch-size 4 --grad-accum 4 \
      --load-in-4bit --use-liger --grad-checkpointing \
      --hourly-rate-usd "${HOURLY_RATE}"

    # 2) Stage-1 SFT (for NF4 Snap-Back scale audit & Q-DRPO comparison)
    "${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
      --run-name "${TAG}_sft_stage1" \
      --algo sft_stage1 \
      --base-model "${MODEL}" \
      --dataset "${ROOT_DIR}/data/train_sft_264.jsonl" \
      --epochs 2 --lr 1e-4 \
      --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 \
      --init-method pissa_niter_4 \
      --batch-size 4 --grad-accum 4 \
      --load-in-4bit --use-liger --packing --grad-checkpointing \
      --hourly-rate-usd "${HOURLY_RATE}"

    # 3) NF4 Snap-Back Erasure scale audit (14B / 27B / 32B)
    "${PY}" "${ROOT_DIR}/src/train/diagnose_nf4_scale.py" \
      --base-model "${MODEL}" \
      --adapter-dir "${ROOT_DIR}/models/${TAG}_sft_stage1" \
      --out "${ROOT_DIR}/results/nf4_snapback_${TAG}.json"

    # 4) Fast Zero-Merge Q-DRPO Cloned-Ref (precompute_ref_log_probs=True -> 2x faster!)
    "${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
      --run-name "${TAG}_qdrpo_cloned_fast" \
      --algo qdrpo_cloned \
      --base-model "${MODEL}" \
      --stage1-adapter "${ROOT_DIR}/models/${TAG}_sft_stage1" \
      --dataset "${ROOT_DIR}/data/train_pref_121.jsonl" \
      --epochs 2 --lr 5e-5 --beta 2.0 \
      --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 \
      --batch-size 4 --grad-accum 4 \
      --load-in-4bit --grad-checkpointing \
      --hourly-rate-usd "${HOURLY_RATE}"

    # 5) Immediate vLLM LoRA Burst Eval of both aligned adapters (2 min each!)
    for AD in "${TAG}_orpo_loraplus_pissa" "${TAG}_qdrpo_cloned_fast"; do
      "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
        --model-id "${MODEL}" \
        --tag "${AD}" \
        --adapter-path "${ROOT_DIR}/models/${AD}" \
        --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
        --out-dir "${ROOT_DIR}/results/raw" \
        --turn 1 \
        --hourly-rate-usd "${HOURLY_RATE}" \
        --cache-dir "${HF_HOME}"
    done
  done
}

run_infer_t2() {
  echo "=== [H100] Burst 2: EGR-2 Repair Turn on Failed Tasks Only ==="
  for EGR_FILE in "${ROOT_DIR}"/data/egr_prompts/*_turn2.jsonl; do
    [[ -f "${EGR_FILE}" ]] || continue
    BASE_TAG="$(basename "${EGR_FILE}" _turn2.jsonl)"
    echo "  -> Running Turn-2 EGR for ${BASE_TAG}"
    "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
      --tier tier_h100_14b_35b \
      --tags "${BASE_TAG}" \
      --prompts "${EGR_FILE}" \
      --out-dir "${ROOT_DIR}/results/raw" \
      --turn 2 \
      --hourly-rate-usd "${HOURLY_RATE}" \
      --cache-dir "${HF_HOME}" \
      ${CLEANUP_FLAG}
  done
}

case "${PHASE}" in
  infer_t1)   run_infer_t1 ;;
  proxy)      run_proxy ;;
  fast_align) run_fast_align ;;
  infer_t2)   run_infer_t2 ;;
  all)        run_infer_t1; run_proxy; run_fast_align ;;
  *) echo "Invalid --phase: ${PHASE}"; exit 1 ;;
esac

echo "=== [H100] Phase '${PHASE}' finished cleanly! ==="
