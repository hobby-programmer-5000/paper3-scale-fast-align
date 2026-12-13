#!/usr/bin/env bash
# Burst 3 Grand Finale (1x H100 NVL 94GB / 150GB RAM):
#   Stage 1: Qwen4-35B-A3B-FP8 Reasoning-Effort Ablation (low/off on RealCVE-25) + 3-Way Turn-2 EGR-2
#   Stage 2: Top Flagship Turn-2 EGR-2 (Q38_27B_HI, DEVSTRAL_24B, GEMMA4_26B_MOE, INKLING2_MINI_26B)
#   Stage 3: Q25_14B NF4 Snap-Back Audit + Ultra-Fast Alignment (1-Stage ORPO+LoRA++PiSSA+Liger vs Q-DRPO) + vLLM LoRA Eval
#   Stage 4: Q25_32B Zero-Training 3B->32B Proxy-Tuning + 32B NF4 Snap-Back + 32B 1-Stage ORPO Fast + vLLM LoRA Eval
#
# Every sub-step is fault-isolated (`|| echo WARN`) and hard-capped by wall-clock timeout + auto-terminate.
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

HOURLY_RATE="2.62"
HARD_TIMEOUT_MIN="85"
GRACE_MIN="15"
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
    echo "[burst3-watchdog] Hard timeout (${HARD_TIMEOUT_MIN}m) reached! Triggering sleep-safe terminate."
    bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min 5
  ) &
  WATCHDOG_PID=$!
  trap '[[ -n "${WATCHDOG_PID}" ]] && kill "${WATCHDOG_PID}" 2>/dev/null || true; bash "${ROOT_DIR}/runpod/self_terminate_guard.sh" --mode wait_or_upload --grace-min "${GRACE_MIN}"' EXIT
fi

purge_hf_cache() {
  echo "[burst3] Purging /tmp/hf_cache to guarantee full container disk headroom..."
  rm -rf /tmp/hf_cache/models--* /tmp/hf_cache/hub/models--* /tmp/hf_cache/blobs/* /tmp/hf_cache/hub/blobs/* /tmp/hf_cache/xet 2>/dev/null || true
  df -h / | tail -n 1
}

echo "================ [BURST 3 / STAGE 1] Qwen4-35B-A3B Effort Ablation + 3-Way Turn-2 EGR-2 ================"
# 1a. Qwen4 Base: Turn-2 EGR-2 (keep cache), then reasoning_effort=low & off on RealCVE-25 (clean after)
"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --model-id "Qwen/Qwen4-35B-A3B-FP8" --tag "QWEN4_35B_A3B_FP8" \
  --dtype auto --max-model-len 24576 --language-model-only --use-token-ids \
  --prompts "${ROOT_DIR}/data/egr_prompts/QWEN4_35B_A3B_FP8_turn2.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 2 --hourly-rate-usd "${HOURLY_RATE}" \
  --cache-dir "${HF_HOME}" --no-prefetch || echo "[WARN] QWEN4_35B_A3B_FP8 turn2 failed"

"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --model-id "Qwen/Qwen4-35B-A3B-FP8" --tag "QWEN4_35B_A3B_FP8_EFF_LOW" \
  --dtype auto --max-model-len 24576 --language-model-only --use-token-ids --reasoning-effort low \
  --prompts "${ROOT_DIR}/data/prompts_realcve25_high.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
  --cache-dir "${HF_HOME}" --no-prefetch || echo "[WARN] QWEN4 EFF_LOW failed"

"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --model-id "Qwen/Qwen4-35B-A3B-FP8" --tag "QWEN4_35B_A3B_FP8_EFF_OFF" \
  --dtype auto --max-model-len 24576 --language-model-only --use-token-ids --reasoning-effort off \
  --prompts "${ROOT_DIR}/data/prompts_realcve25_high.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
  --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] QWEN4 EFF_OFF failed"
purge_hf_cache

# 1b. Cyber-Frost-35B-FP8 Turn-2 EGR-2
"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --model-id "Blackfrost-AI/Cyber-Frost-35B-FP8" --tag "SEC_CYBER_FROST_35B_FP8" \
  --dtype auto --max-model-len 24576 --language-model-only --use-token-ids \
  --prompts "${ROOT_DIR}/data/egr_prompts/SEC_CYBER_FROST_35B_FP8_turn2.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 2 --hourly-rate-usd "${HOURLY_RATE}" \
  --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] SEC_CYBER_FROST_35B_FP8 turn2 failed"
purge_hf_cache

# 1c. Qwen4-35B-A3B-Cyber-FP8 Turn-2 EGR-2
"${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
  --model-id "sergiogmn/Qwen4-35B-A3B-Cyber-FP8" --tag "SEC_QWEN4_CYBER_35B_FP8" \
  --dtype auto --max-model-len 24576 --language-model-only --use-token-ids \
  --prompts "${ROOT_DIR}/data/egr_prompts/SEC_QWEN4_CYBER_35B_FP8_turn2.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 2 --hourly-rate-usd "${HOURLY_RATE}" \
  --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] SEC_QWEN4_CYBER_35B_FP8 turn2 failed"
purge_hf_cache

echo "================ [BURST 3 / STAGE 2] Top Flagship Turn-2 EGR-2 ================"
for ITEM in \
  "Q38_27B_HI|Qwen/Qwen3.8-27B" \
  "DEVSTRAL_24B|mistralai/Devstral-Small-2-24B-Instruct-2512" \
  "GEMMA4_26B_MOE|google/gemma-4-26B-A4B-it" \
  "INKLING2_MINI_26B|thinkingmachines/Inkling-2-Mini"
do
  TAG="${ITEM%%|*}"
  MID="${ITEM#*|}"
  echo "--- Turn-2 EGR-2: ${TAG} (${MID}) ---"
  "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
    --model-id "${MID}" --tag "${TAG}" \
    --dtype bfloat16 --max-model-len 24576 \
    --prompts "${ROOT_DIR}/data/egr_prompts/${TAG}_turn2.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" --turn 2 --hourly-rate-usd "${HOURLY_RATE}" \
    --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] ${TAG} turn2 failed"
  purge_hf_cache
done

echo "================ [BURST 3 / STAGE 3] Q25_14B NF4 Snap-Back + Ultra-Fast Alignment (ORPO vs Q-DRPO) ================"
M14="Qwen/Qwen2.5-Coder-14B-Instruct"

# 3a. Stage-1 SFT (NF4 4-bit, 1 epoch, LoRA+ 16x)
"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_14B_sft_stage1" --algo sft_stage1 --base-model "${M14}" \
  --dataset "${ROOT_DIR}/data/train_sft_264.jsonl" \
  --epochs 1 --lr 1e-4 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 --init-method gaussian \
  --batch-size 4 --grad-accum 4 --max-length 1024 --load-in-4bit --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_14B sft_stage1 failed"

# 3b. 14B NF4 Snap-Back Scale Diagnostic
"${PY}" "${ROOT_DIR}/src/train/diagnose_nf4_scale.py" \
  --base-model "${M14}" --adapter-dir "${ROOT_DIR}/models/Q25_14B_sft_stage1" \
  --out "${ROOT_DIR}/results/nf4_snapback_14b.json" || echo "[WARN] 14B NF4 Snap-Back failed"

# 3c. Monolithic 1-Stage ORPO + LoRA+ 16x + PiSSA + Liger (PURE BF16 on 94GB H100!)
"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_14B_ORPO_FAST" --algo orpo --base-model "${M14}" \
  --dataset "${ROOT_DIR}/data/train_pref_121.jsonl" \
  --epochs 2 --lr 5e-5 --beta 0.2 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 --init-method pissa_niter_4 \
  --batch-size 2 --grad-accum 4 --max-length 1024 --use-liger --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_14B_ORPO_FAST failed"

# 3d. Fast Zero-Merge Q-DRPO Cloned-Ref (precompute_ref_log_probs=True, NF4)
"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_14B_QDRPO_FAST" --algo qdrpo_cloned --base-model "${M14}" \
  --stage1-adapter "${ROOT_DIR}/models/Q25_14B_sft_stage1" \
  --dataset "${ROOT_DIR}/data/train_pref_121.jsonl" \
  --epochs 2 --lr 5e-5 --beta 2.0 --sft-weight 0.2 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 --init-method gaussian \
  --batch-size 2 --grad-accum 4 --max-length 1024 --load-in-4bit --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_14B_QDRPO_FAST failed"

# 3e. vLLM Native LoRA Evaluation of BOTH 14B aligned adapters (155 prompts each)
if [[ -d "${ROOT_DIR}/models/Q25_14B_ORPO_FAST" ]]; then
  "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
    --model-id "${M14}" --tag "Q25_14B_ORPO_FAST" \
    --adapter-path "${ROOT_DIR}/models/Q25_14B_ORPO_FAST" \
    --dtype bfloat16 --max-model-len 16384 \
    --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
    --cache-dir "${HF_HOME}" --no-prefetch || echo "[WARN] eval Q25_14B_ORPO_FAST failed"
fi

if [[ -d "${ROOT_DIR}/models/Q25_14B_QDRPO_FAST" ]]; then
  "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
    --model-id "${M14}" --tag "Q25_14B_QDRPO_FAST" \
    --adapter-path "${ROOT_DIR}/models/Q25_14B_QDRPO_FAST" \
    --dtype bfloat16 --max-model-len 16384 \
    --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
    --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] eval Q25_14B_QDRPO_FAST failed"
fi
purge_hf_cache

echo "================ [BURST 3 / STAGE 4] Q25_32B Proxy-Tuning (0s Train) + 32B NF4 Snap-Back + 32B ORPO Fast ================"
M32="Qwen/Qwen2.5-Coder-32B-Instruct"

# 4a. Zero-Training 3B->32B Proxy-Tuning (4-bit large + BF16 3B, batch=4 -> zero OOM, fast!)
"${PY}" "${ROOT_DIR}/src/infer/proxy_tuning_generate.py" \
  --tag "PROXY_Q25_32B_BY_Q3_STACK_4B" \
  --large-model "${M32}" \
  --small-base-model "Qwen/Qwen2.5-Coder-3B-Instruct" \
  --small-adapter "${ROOT_DIR}/adapters/Q3_qdrpo_residual_stack" \
  --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
  --out-dir "${ROOT_DIR}/results/raw" --turn 1 --alpha 1.0 --batch-size 4 --load-large-in-4bit \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Proxy-Tuning 32B failed"

# 4b. 32B Stage-1 SFT (NF4) + 32B NF4 Snap-Back Scale Diagnostic
"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_32B_sft_stage1" --algo sft_stage1 --base-model "${M32}" \
  --dataset "${ROOT_DIR}/data/train_sft_264.jsonl" \
  --epochs 1 --lr 1e-4 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 --init-method gaussian \
  --batch-size 2 --grad-accum 8 --max-length 1024 --load-in-4bit --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_32B sft_stage1 failed"

"${PY}" "${ROOT_DIR}/src/train/diagnose_nf4_scale.py" \
  --base-model "${M32}" --adapter-dir "${ROOT_DIR}/models/Q25_32B_sft_stage1" \
  --out "${ROOT_DIR}/results/nf4_snapback_32b.json" || echo "[WARN] 32B NF4 Snap-Back failed"

# 4c. 32B Monolithic 1-Stage ORPO + LoRA+ 16x (NF4) + vLLM Native LoRA Eval
"${PY}" "${ROOT_DIR}/src/train/fast_align_trainer.py" \
  --run-name "Q25_32B_ORPO_FAST" --algo orpo --base-model "${M32}" \
  --dataset "${ROOT_DIR}/data/train_pref_121.jsonl" \
  --epochs 2 --lr 5e-5 --beta 0.2 --lora-r 16 --lora-alpha 32 --lora-plus-ratio 16.0 --init-method gaussian \
  --batch-size 2 --grad-accum 4 --max-length 1024 --load-in-4bit --grad-checkpointing \
  --hourly-rate-usd "${HOURLY_RATE}" || echo "[WARN] Q25_32B_ORPO_FAST failed"

if [[ -d "${ROOT_DIR}/models/Q25_32B_ORPO_FAST" ]]; then
  "${PY}" "${ROOT_DIR}/src/infer/vllm_burst_generate.py" \
    --model-id "${M32}" --tag "Q25_32B_ORPO_FAST" \
    --adapter-path "${ROOT_DIR}/models/Q25_32B_ORPO_FAST" \
    --dtype bfloat16 --max-model-len 16384 \
    --prompts "${ROOT_DIR}/data/prompts_turn1_all.jsonl" \
    --out-dir "${ROOT_DIR}/results/raw" --turn 1 --hourly-rate-usd "${HOURLY_RATE}" \
    --cache-dir "${HF_HOME}" --cleanup-cache --no-prefetch || echo "[WARN] eval Q25_32B_ORPO_FAST failed"
fi
purge_hf_cache

echo "================ [BURST 3] ALL STAGES FINISHED! ================"
