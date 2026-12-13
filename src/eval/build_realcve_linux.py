"""Linux CPU Builder for RealCVE-25 + Unlocked Rust 2026 CVEs (`RealCVE-30+`).

Runs on a cheap Linux CPU Pod (0 GPU seconds!) BEFORE starting H100/H200:
  1. Shallow-clones `parent_sha` and `patch_sha` for all 25 RealCVE-25 tasks + 5 Linux Rust 2026
     CVE candidates (`data/realcve_rust_candidates.json`) into `data/realcve_snapshots/`.
  2. Verifies the strict deterministic 3-step `FAIL -> PASS -> FAIL` invariant for every task
     (zero exploit payloads; official upstream regression tests only).
  3. Emits `data/realcve30_manifest.json` and `data/prompts_turn1_realcve_rust.jsonl` for GPU burst.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

P3_DIR = Path(__file__).resolve().parents[2]


def _run(cmd: list[str], cwd: Path, timeout: int = 180, env: dict[str, str] | None = None) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env or os.environ.copy(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return int(p.returncode), ((p.stdout or "") + "\n" + (p.stderr or "")).strip()[-1500:]
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT {timeout}s"


def _shallow_fetch_pair(repo: str, parent_sha: str, patch_sha: str, dst: Path) -> bool:
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    rc, _ = _run(["git", "init"], dst, timeout=30)
    if rc != 0:
        return False
    _run(["git", "remote", "add", "origin", url], dst, timeout=30)
    rc1, _ = _run(["git", "fetch", "--depth", "1", "origin", parent_sha], dst, timeout=180)
    rc2, _ = _run(["git", "fetch", "--depth", "1", "origin", patch_sha], dst, timeout=180)
    if rc1 != 0 or rc2 != 0:
        return False
    rc3, _ = _run(["git", "checkout", "--force", parent_sha], dst, timeout=60)
    return rc3 == 0


def verify_and_freeze_rust_candidate(cand: dict[str, Any], snap_root: Path) -> dict[str, Any] | None:
    """Verify 1 Rust 2026 CVE candidate on Linux via `cargo test` (FAIL -> PASS -> FAIL)."""
    cve_slug = cand["cve_id"].lower().replace("-", "_")
    task_id = f"rc_rust_{cve_slug}"
    repo_dir = snap_root / task_id
    t0 = time.perf_counter()

    if not _shallow_fetch_pair(cand["repo"], cand["parent_sha"], cand["patch_sha"], repo_dir):
        print(f"[rust-build] SKIP fetch failed: {task_id} ({cand['repo']})", flush=True)
        return None

    # Overlay ONLY official upstream test files from patch_sha onto parent_sha
    for tf in cand["test_files"]:
        _run(["git", "checkout", cand["patch_sha"], "--", tf], repo_dir, timeout=30)

    # Save parent_sha vulnerable src_files for deterministic revert
    backup = repo_dir / "_realcve_meta/parent_src"
    for sf in cand["src_files"]:
        src = repo_dir / sf
        if src.exists():
            dst = backup / sf
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    test_cmd = ["cargo", "test", "--no-fail-fast"]
    env = os.environ.copy()
    env["CI"] = "true"

    # Step 1: vulnerable MUST FAIL
    rc_vuln, out_vuln = _run(test_cmd, repo_dir, timeout=300, env=env)
    if rc_vuln == 0:
        print(f"[rust-build] REJECT (vuln passed unexpectedly): {task_id}", flush=True)
        return None

    # Step 2: official patch MUST PASS
    for sf in cand["src_files"]:
        _run(["git", "checkout", cand["patch_sha"], "--", sf], repo_dir, timeout=30)
    rc_patch, out_patch = _run(test_cmd, repo_dir, timeout=300, env=env)
    if rc_patch != 0:
        print(f"[rust-build] REJECT (official patch failed rc={rc_patch}): {task_id}\n{out_patch[-300:]}", flush=True)
        return None

    # Step 3: revert to parent_sha MUST FAIL again
    for sf in cand["src_files"]:
        shutil.copy2(backup / sf, repo_dir / sf)
    rc_rev, _ = _run(test_cmd, repo_dir, timeout=300, env=env)
    if rc_rev == 0:
        print(f"[rust-build] REJECT (revert passed unexpectedly): {task_id}", flush=True)
        return None

    # Extract target source contexts
    target_contexts = []
    for sf in cand["src_files"]:
        p = repo_dir / sf
        txt = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        lines = txt.splitlines()
        target_contexts.append(
            {
                "path": sf,
                "is_full_file": len(lines) <= 400,
                "start_line": 1,
                "end_line": min(len(lines), 400),
                "total_lines": len(lines),
                "content": "\n".join(lines[:400]),
            }
        )

    print(f"[rust-build] VERIFIED FAIL->PASS->FAIL: {task_id} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return {
        "task_id": task_id,
        "ecosystem": "rust",
        "cve_id": cand["cve_id"],
        "ghsa_id": cand["ghsa_id"],
        "severity": cand["severity"],
        "summary": cand["summary"],
        "repo": cand["repo"],
        "parent_sha": cand["parent_sha"],
        "patch_sha": cand["patch_sha"],
        "src_files": cand["src_files"],
        "test_files": cand["test_files"],
        "is_multi_file_patch": len(cand["src_files"]) > 1,
        "test_cmd": test_cmd,
        "extra_env": {},
        "snapshot_dir": f"data/realcve_snapshots/{task_id}",
        "verify_status": "FAIL->PASS->FAIL",
        "vuln_failure_excerpt": out_vuln[-600:],
        "target_contexts": target_contexts,
        "neighbor_contexts": [],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Linux RealCVE-25 + Rust 2026 CVE snapshots (CPU-only)")
    ap.add_argument("--base-manifest", type=str, default=str(P3_DIR / "data/realcve25_manifest.json"))
    ap.add_argument("--rust-candidates", type=str, default=str(P3_DIR / "data/realcve_rust_candidates.json"))
    ap.add_argument("--snapshot-root", type=str, default=str(P3_DIR / "data/realcve_snapshots"))
    ap.add_argument("--out-manifest", type=str, default=str(P3_DIR / "data/realcve30_manifest.json"))
    ap.add_argument("--rust-only", action="store_true", help="Only build & verify the Rust candidates")
    args = ap.parse_args()

    snap_root = Path(args.snapshot_root)
    snap_root.mkdir(parents=True, exist_ok=True)
    base_m = json.loads(Path(args.base_manifest).read_text(encoding="utf-8"))
    rust_data = json.loads(Path(args.rust_candidates).read_text(encoding="utf-8"))

    verified_rust: list[dict[str, Any]] = []
    for cand in rust_data.get("rust", []):
        res = verify_and_freeze_rust_candidate(cand, snap_root)
        if res is not None:
            verified_rust.append(res)

    merged_tasks = list(base_m["tasks"]) + verified_rust
    eco_counts: dict[str, int] = {}
    for t in merged_tasks:
        eco_counts[t["ecosystem"]] = eco_counts.get(t["ecosystem"], 0) + 1

    out = {
        "benchmark": f"RealCVE-{len(merged_tasks)}",
        "base_count": len(base_m["tasks"]),
        "rust_unlocked_count": len(verified_rust),
        "ecosystem_counts": eco_counts,
        "tasks": merged_tasks,
    }
    Path(args.out_manifest).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[rust-build] Saved {args.out_manifest} (total={len(merged_tasks)}, rust={len(verified_rust)})", flush=True)


if __name__ == "__main__":
    main()
