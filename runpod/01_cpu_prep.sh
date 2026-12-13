#!/usr/bin/env bash
# Stage 1 (0 GPU seconds): Run on a cheap Linux CPU Pod attached to your RunPod Network Volume.
# Downloads model weights + builds/verifies Rust 2026 CVE snapshots before touching any H100/H200!
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "=== [CPU Prep] 1/2 Building & verifying Linux Rust 2026 CVE snapshots (FAIL->PASS->FAIL) ==="
python3 "${ROOT_DIR}/src/eval/build_realcve_linux.py" \
  --base-manifest "${ROOT_DIR}/data/realcve25_manifest.json" \
  --rust-candidates "${ROOT_DIR}/data/realcve_rust_candidates.json" \
  --snapshot-root "${ROOT_DIR}/data/realcve_snapshots" \
  --out-manifest "${ROOT_DIR}/data/realcve30_manifest.json"

echo "=== [CPU Prep] 2/2 Prefetching Tier-1 H100 models to ${HF_HOME} via hf_transfer ==="
python3 - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download

reg = json.loads(Path("configs/models_registry.json").read_text(encoding="utf-8"))
cache_dir = os.environ["HF_HOME"]
for entry in reg["tier_h100_14b_35b"]:
    mid = entry["model_id"]
    print(f"[prefetch] {entry['tag']} -> {mid}", flush=True)
    snapshot_download(repo_id=mid, cache_dir=cache_dir, ignore_patterns=["*.msgpack", "*.h5", "original/*"])
print("[prefetch] All Tier-1 H100 weights cached!", flush=True)
PY

echo "=== [CPU Prep] DONE! Detach this CPU Pod and attach the Network Volume to 1x H100 80GB. ==="
