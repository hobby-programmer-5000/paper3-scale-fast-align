#!/usr/bin/env bash
# Sleep-Safe Pod Finalizer: Bundles results (+SHA256), optionally uploads to GitHub Release,
# waits for local SSH harvest verification (bounded grace window), then PERMANENTLY DELETES the Pod.
#
# Usage:
#   bash runpod/self_terminate_guard.sh --mode wait_or_upload --grace-min 15
#   bash runpod/self_terminate_guard.sh --mode force_delete
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="wait_or_upload"
GRACE_MIN="15"
INCLUDE_MODELS="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --grace-min) GRACE_MIN="$2"; shift 2 ;;
    --include-models) INCLUDE_MODELS="1"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

terminate_pod_now() {
  # Load RunPod container environment variables even in non-interactive SSH shells
  [[ -f /etc/rp_environment ]] && source /etc/rp_environment || true
  [[ -f /etc/environment ]] && source /etc/environment || true
  local pid="${RUNPOD_POD_ID:-${P3_POD_ID:-}}"
  if [[ -z "${pid}" ]]; then
    echo "[sleep-guard] RUNPOD_POD_ID is not set (not inside RunPod). Skipping pod delete."
    return 0
  fi
  echo "[sleep-guard] PERMANENTLY TERMINATING RunPod ${pid} (GPU + Volume billing -> \$0)..."
  runpodctl pod delete "${pid}" 2>/dev/null \
    || runpodctl remove pod "${pid}" 2>/dev/null \
    || runpodctl pod stop "${pid}" 2>/dev/null \
    || runpodctl stop pod "${pid}" 2>/dev/null \
    || echo "[sleep-guard] WARN: runpodctl command failed; verify manually."
}

if [[ "${MODE}" == "force_delete" ]]; then
  terminate_pod_now
  exit 0
fi

mkdir -p "${ROOT_DIR}/results"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
BUNDLE="${ROOT_DIR}/results/harvest_bundle_${TS}.tar.gz"
SHA_FILE="${ROOT_DIR}/results/HARVEST_SHA256.txt"
COMPLETE_FLAG="${ROOT_DIR}/results/BURST_COMPLETE.flag"
VERIFIED_FLAG="${ROOT_DIR}/results/HARVEST_VERIFIED.flag"

echo "[sleep-guard] Packaging results bundle -> ${BUNDLE}"
TAR_TARGETS=("results/raw")
[[ -f "${ROOT_DIR}/results/train_runs_ledger.json" ]] && TAR_TARGETS+=("results/train_runs_ledger.json")
for f in "${ROOT_DIR}"/results/nf4_snapback_*.json; do
  [[ -f "$f" ]] && TAR_TARGETS+=("results/$(basename "$f")")
done
if [[ "${INCLUDE_MODELS}" == "1" && -d "${ROOT_DIR}/models" ]]; then
  TAR_TARGETS+=("models")
fi

(
  cd "${ROOT_DIR}"
  tar -czf "${BUNDLE}" "${TAR_TARGETS[@]}" 2>/dev/null || tar -czf "${BUNDLE}" results
  sha256sum "${BUNDLE}" > "${SHA_FILE}"
)
cp "${BUNDLE}" "${ROOT_DIR}/results/harvest_latest.tar.gz"
sha256sum "${ROOT_DIR}/results/harvest_latest.tar.gz" > "${ROOT_DIR}/results/harvest_latest.sha256"
echo "${TS}" > "${COMPLETE_FLAG}"
echo "[sleep-guard] Bundle ready & BURST_COMPLETE.flag written."

# Optional zero-PC cloud backup via GitHub Release if GH_TOKEN is provided
UPLOADED="0"
if [[ -n "${GH_TOKEN:-}" ]]; then
  echo "[sleep-guard] GH_TOKEN detected — uploading bundle to GitHub Release run-${TS}..."
  if command -v gh >/dev/null 2>&1; then
    if gh release create "run-${TS}" "${BUNDLE}" "${SHA_FILE}" \
         --repo hobby-programmer-5000/paper3-scale-fast-align \
         --title "RunPod Burst ${TS}" \
         --notes "Automated sleep-safe harvest bundle (${TS})." ; then
      UPLOADED="1"
      echo "[sleep-guard] GitHub Release upload VERIFIED!"
    fi
  fi
fi

# Wait for local PC SSH watcher to download & write HARVEST_VERIFIED.flag (bounded grace window)
if [[ "${UPLOADED}" == "0" && "${GRACE_MIN}" -gt 0 ]]; then
  echo "[sleep-guard] Waiting up to ${GRACE_MIN} min for local PC harvest (HARVEST_VERIFIED.flag)..."
  MAX_WAIT=$(( GRACE_MIN * 60 ))
  ELAPSED=0
  while [[ "${ELAPSED}" -lt "${MAX_WAIT}" ]]; do
    if [[ -f "${VERIFIED_FLAG}" ]]; then
      echo "[sleep-guard] Local PC harvest VERIFIED! Proceeding to immediate Pod termination."
      break
    fi
    sleep 10
    ELAPSED=$(( ELAPSED + 10 ))
  done
  if [[ ! -f "${VERIFIED_FLAG}" ]]; then
    echo "[sleep-guard] Grace window (${GRACE_MIN}m) reached without local harvest; terminating Pod to protect \$15 budget!"
  fi
fi

terminate_pod_now
