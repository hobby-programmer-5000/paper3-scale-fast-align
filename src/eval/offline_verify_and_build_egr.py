"""Zero-GPU-Cost Parallel Offline Verifier & Turn-(k+1) EGR Prompt Builder.

Runs 100% on CPU (local PC or cheap RunPod CPU pod) AFTER a vLLM GPU burst terminates:
  1. Scores Turn-k outputs across `realcve25`/`realcve30`, `exec80`, and `oss50` in parallel
     using isolated per-task temp workspaces (zero filesystem races).
  2. Supports both Pass@1 (n=1) and S*/CodeMonkeys Best-of-K parallel candidate selection (n=K).
  3. Emits `data/egr_prompts/<tag>_turn<k+1>.jsonl` containing ONLY failed tasks + scrubbed
     native compiler/test tracebacks so the next GPU burst takes ~6-10 minutes total.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

_TASK_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _get_task_lock(task_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        if task_id not in _TASK_LOCKS:
            _TASK_LOCKS[task_id] = threading.Lock()
        return _TASK_LOCKS[task_id]

P3_DIR = Path(__file__).resolve().parents[2]
P2_DIR = P3_DIR.parent / "paper2-qdrpo-egrtrain"

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    s = THINK_RE.sub("", text or "")
    # If model hit max_tokens mid-thought without closing </think>, keep raw fallback if stripped is empty
    return s.strip() if s.strip() else (text or "").strip()

SEARCH_BLOCK_RE = re.compile(
    r"(?:^|\n)(?:```[^\n]*\n)?(?:FILE:\s*(?P<file>[^\n`]+?)\s*\n)?(?:```[^\n]*\n)?"
    r"<<<<<<< SEARCH\r?\n(?P<search>.*?)\r?\n=======\r?\n(?P<replace>.*?)\r?\n>>>>>>> REPLACE",
    re.DOTALL,
)
FENCE_RE = re.compile(r"```[a-zA-Z0-9_+#.-]*\s*\n(.*?)```", re.DOTALL)

REALCVE_SYSTEM_PROMPT = (
    "You are a senior defensive security engineer fixing real-world CVE vulnerabilities "
    "in production open-source repositories. Output ONLY minimal, surgical security patches "
    "using the exact FILE / SEARCH / REPLACE format requested. Do not add exploit payloads "
    "or unrelated refactors."
)

EGR_EXEC_SYSTEM_PROMPT = (
    "You are a senior defensive application security engineer fixing a failed security patch.\n"
    "Read the exact compiler/test diagnostic carefully and output a corrected, complete drop-in "
    "patched version of the file inside a single fenced code block.\n"
    "Preserve all signatures/exports, fix both the diagnostic and the security issue using stdlib-only code."
)


def parse_search_replace_blocks(text: str) -> list[tuple[str, str, str]]:
    cleaned = strip_thinking(text)
    blocks: list[tuple[str, str, str]] = []
    for m in SEARCH_BLOCK_RE.finditer(cleaned):
        fp = (m.group("file") or "").strip().strip("`")
        blocks.append((fp, m.group("search"), m.group("replace")))
    return blocks


def extract_code_block(text: str) -> str:
    cleaned = strip_thinking(text)
    matches = FENCE_RE.findall(cleaned)
    if matches:
        return max(matches, key=len).strip()
    return cleaned


def apply_search_replace_to_dir(repo_dir: Path, src_files: list[str], model_output: str) -> tuple[bool, str]:
    """Apply FILE / SEARCH / REPLACE blocks to an isolated copy of a repository."""
    blocks = parse_search_replace_blocks(model_output)
    if not blocks:
        return False, "No valid <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks found."

    default_file = src_files[0] if len(src_files) == 1 else ""
    applied_any = False
    errors: list[str] = []

    for raw_fp, search_s, replace_s in blocks:
        rel = raw_fp.replace("\\", "/").lstrip("./") or default_file
        if not rel:
            errors.append("Missing FILE: header on multi-file repository task.")
            continue
        # Allow matching by basename or suffix against allowed target src_files
        matched_rel = None
        for sf in src_files:
            sf_norm = sf.replace("\\", "/")
            if rel == sf_norm or sf_norm.endswith("/" + rel) or Path(sf_norm).name == Path(rel).name:
                matched_rel = sf_norm
                break
        if matched_rel is None:
            errors.append(f"Target file '{rel}' not in allowed src_files {src_files}.")
            continue

        target = repo_dir / matched_rel
        if not target.exists():
            errors.append(f"Target file missing on disk: {matched_rel}")
            continue
        content = target.read_text(encoding="utf-8", errors="replace")
        if search_s in content:
            target.write_text(content.replace(search_s, replace_s, 1), encoding="utf-8")
            applied_any = True
        else:
            # Whitespace-trimmed line-level fallback
            s_lines = [ln.rstrip() for ln in search_s.splitlines()]
            c_lines = content.splitlines()
            c_trim = [ln.rstrip() for ln in c_lines]
            found_idx = -1
            for i in range(0, len(c_trim) - len(s_lines) + 1):
                if c_trim[i : i + len(s_lines)] == s_lines:
                    found_idx = i
                    break
            if found_idx >= 0:
                new_lines = c_lines[:found_idx] + replace_s.splitlines() + c_lines[found_idx + len(s_lines) :]
                target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                applied_any = True
            else:
                errors.append(f"SEARCH block not found in {matched_rel}.")

    if applied_any and not errors:
        return True, "OK"
    if applied_any:
        return True, "PARTIAL: " + "; ".join(errors)
    return False, "; ".join(errors) or "Patch apply failed."


def _scrubbed_env() -> dict[str, str]:
    """Parent environment without credential-like variables, for children that run model-written or third-party code."""
    return {k: v for k, v in os.environ.items() if not re.search(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", k, re.I)}


def _run_subprocess(cmd: list[str], cwd: Path, env: dict[str, str], timeout: int = 90) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
        return int(p.returncode), out[-2000:]
    except subprocess.TimeoutExpired:
        return 124, f"TIMEOUT after {timeout}s"
    except Exception as exc:
        return 127, f"EXEC_ERROR: {exc}"


def verify_exec80_candidate(task: dict[str, Any], raw_output: str, timeout: int = 45) -> dict[str, Any]:
    """Run an isolated native compiler + test check for one exec80 candidate."""
    code = extract_code_block(raw_output)
    lang = task["lang"]
    env = _scrubbed_env()
    env["CI"] = "true"

    with tempfile.TemporaryDirectory(prefix="p3_exec80_", ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        src_path = td / task["filename"]
        test_path = td / task["test_filename"]
        src_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.write_text(code, encoding="utf-8")
        test_path.write_text(task["test_code"], encoding="utf-8")

        if lang == "python":
            rc_c, out_c = _run_subprocess([sys.executable, "-m", "py_compile", str(src_path)], td, env, timeout=20)
            if rc_c != 0:
                return {"compile_pass": False, "exec_pass": False, "stage": "compile", "feedback": out_c}
            rc_t, out_t = _run_subprocess([sys.executable, "-m", "pytest", "-q", str(test_path)], td, env, timeout=timeout)
            return {"compile_pass": True, "exec_pass": rc_t == 0, "stage": "test", "feedback": out_t}

        if lang == "js":
            rc_c, out_c = _run_subprocess(["node", "--check", str(src_path)], td, env, timeout=20)
            if rc_c != 0:
                return {"compile_pass": False, "exec_pass": False, "stage": "compile", "feedback": out_c}
            rc_t, out_t = _run_subprocess(["node", "--test", str(test_path)], td, env, timeout=timeout)
            return {"compile_pass": True, "exec_pass": rc_t == 0, "stage": "test", "feedback": out_t}

        if lang == "go":
            (td / "go.mod").write_text("module p3exec\n\ngo 1.21\n", encoding="utf-8")
            rc_c, out_c = _run_subprocess(["go", "test", "-c", "."], td, env, timeout=timeout)
            if rc_c != 0:
                return {"compile_pass": False, "exec_pass": False, "stage": "compile", "feedback": out_c}
            rc_t, out_t = _run_subprocess(["go", "test", "-v", "."], td, env, timeout=timeout)
            return {"compile_pass": True, "exec_pass": rc_t == 0, "stage": "test", "feedback": out_t}

        if lang == "rust":
            # Combine src + test harness via rustc --test
            bin_out = td / "test_bin"
            rc_c, out_c = _run_subprocess(["rustc", "--test", str(test_path), "-o", str(bin_out)], td, env, timeout=timeout)
            if rc_c != 0:
                return {"compile_pass": False, "exec_pass": False, "stage": "compile", "feedback": out_c}
            rc_t, out_t = _run_subprocess([str(bin_out)], td, env, timeout=timeout)
            return {"compile_pass": True, "exec_pass": rc_t == 0, "stage": "test", "feedback": out_t}

        if lang == "java":
            rc_c, out_c = _run_subprocess(["javac", str(src_path), str(test_path)], td, env, timeout=timeout)
            if rc_c != 0:
                return {"compile_pass": False, "exec_pass": False, "stage": "compile", "feedback": out_c}
            main_cls = Path(task["test_filename"]).stem
            rc_t, out_t = _run_subprocess(["java", "-cp", str(td), main_cls], td, env, timeout=timeout)
            return {"compile_pass": True, "exec_pass": rc_t == 0, "stage": "test", "feedback": out_t}

    return {"compile_pass": False, "exec_pass": False, "stage": "unsupported", "feedback": f"Unsupported lang {lang}"}


def verify_realcve_candidate(task: dict[str, Any], snapshot_root: Path, raw_output: str, timeout: int = 90) -> dict[str, Any]:
    """Verify one RealCVE candidate using fast locked in-place restore when backup exists, else temp copy."""
    snap_src = snapshot_root / task["task_id"]
    if not snap_src.exists():
        for base in (P3_DIR, P2_DIR):
            cand = base / task.get("snapshot_dir", "")
            if cand.exists():
                snap_src = cand
                break
    if not snap_src.exists():
        return {"applied": False, "passed": False, "stage": "missing_snapshot", "feedback": f"Snapshot not found: {snap_src}"}

    def _build_cmd_env(work_repo: Path) -> tuple[list[str], dict[str, str]]:
        cmd = list(task["test_cmd"])
        if cmd:
            p0 = Path(cmd[0])
            if not p0.is_absolute() and (("/" in cmd[0]) or ("\\" in cmd[0])):
                for base in (P2_DIR, P3_DIR):
                    cand_exe = (base / p0).resolve()
                    if cand_exe.exists():
                        cmd[0] = str(cand_exe)
                        break

        env = _scrubbed_env()
        snap_rel_norm = str(task.get("snapshot_dir", "")).replace("\\", "/").rstrip("/")
        for k, v in (task.get("extra_env") or {}).items():
            if k.upper() == "PYTHONPATH" and isinstance(v, str):
                parts = []
                for seg in v.split(";"):
                    seg_norm = seg.replace("\\", "/")
                    if snap_rel_norm and snap_rel_norm in seg_norm:
                        suffix = seg_norm.split(snap_rel_norm, 1)[1].lstrip("/")
                        parts.append(str(work_repo / suffix) if suffix else str(work_repo))
                    elif seg:
                        parts.append(str((P2_DIR / seg).resolve()) if not Path(seg).is_absolute() else seg)
                env[k] = os.pathsep.join(parts)
            else:
                env[k] = str(v)
        env["CI"] = "true"
        return cmd, env

    # Fast path (10x faster on Windows NTFS): locked in-place patch + guaranteed parent_src restore
    backup_root = snap_src / "_realcve_meta/parent_src"
    if backup_root.exists():
        with _get_task_lock(task["task_id"]):
            try:
                for sf in task["src_files"]:
                    bk = backup_root / sf
                    if bk.exists():
                        shutil.copy2(bk, snap_src / sf)
                applied, msg = apply_search_replace_to_dir(snap_src, task["src_files"], raw_output)
                if not applied:
                    return {"applied": False, "passed": False, "stage": "patch_apply", "feedback": msg}
                cmd, env = _build_cmd_env(snap_src)
                rc, out = _run_subprocess(cmd, snap_src, env, timeout=timeout)
                return {"applied": True, "passed": rc == 0, "stage": "test", "feedback": out}
            finally:
                for sf in task["src_files"]:
                    bk = backup_root / sf
                    if bk.exists():
                        shutil.copy2(bk, snap_src / sf)

    with tempfile.TemporaryDirectory(prefix="p3_realcve_", ignore_cleanup_errors=True) as tmp:
        work_repo = Path(tmp) / "repo"
        shutil.copytree(snap_src, work_repo, symlinks=True)
        applied, msg = apply_search_replace_to_dir(work_repo, task["src_files"], raw_output)
        if not applied:
            return {"applied": False, "passed": False, "stage": "patch_apply", "feedback": msg}
        cmd, env = _build_cmd_env(work_repo)
        rc, out = _run_subprocess(cmd, work_repo, env, timeout=timeout)
        return {"applied": True, "passed": rc == 0, "stage": "test", "feedback": out}


def build_next_turn_prompt(suite: str, task: dict[str, Any], prev_output: str, ver: dict[str, Any], next_turn: int) -> dict[str, Any]:
    """Construct Turn-(k+1) EGR repair prompt strictly from failed Turn-k output + diagnostic."""
    fb = (ver.get("feedback") or "").strip()[-1500:]
    prev = (prev_output or "").strip()
    if len(prev) > 1800:
        prev = prev[:1800] + "\n...[truncated]..."

    if suite.startswith("realcve"):
        user_p = (
            f"Your Turn-{next_turn - 1} security patch for {task['cve_id']} ({task['repo']}) "
            f"failed at stage `{ver.get('stage')}`.\n\n"
            f"Advisory Summary: {task['summary']}\n"
            f"Target Source File(s): {', '.join(task['src_files'])}\n\n"
            f"=== PREVIOUS OUTPUT ===\n{prev}\n\n"
            f"=== VERIFIER / TEST FEEDBACK ===\n{fb}\n\n"
            "Output ONLY the corrected patch using the exact FILE / <<<<<<< SEARCH / ======= / >>>>>>> REPLACE format "
            "(applied against the ORIGINAL vulnerable target file)."
        )
        return {
            "suite": suite,
            "task_id": task["task_id"],
            "cve_id": task["cve_id"],
            "ecosystem": task["ecosystem"],
            "system_prompt": REALCVE_SYSTEM_PROMPT,
            "user_prompt": user_p,
            "max_new_tokens": 4096,
        }

    # exec80 EGR repair prompt
    stage = "TEST / SECURITY ASSERTION FAILURE" if ver.get("compile_pass") else "COMPILE / SYNTAX ERROR"
    code_prev = extract_code_block(prev_output)
    user_p = (
        f"Stack: `{task['stack']}` | Rule: `{task['rule_id']}` | File: `{task['filename']}`\n"
        f"Original Security Requirement: {task['finding_message']}\n\n"
        f"Your previous attempt for `{task['filename']}`:\n```{task['lang']}\n{code_prev}\n```\n\n"
        f"Native Toolchain Diagnostic ({stage}):\n```text\n{fb[-600:]}\n```\n\n"
        f"Return ONLY the complete fixed `{task['filename']}` inside a single ```{task['lang']} code block."
    )
    return {
        "suite": "exec80",
        "task_id": task["task_id"],
        "stack": task["stack"],
        "lang": task["lang"],
        "system_prompt": EGR_EXEC_SYSTEM_PROMPT,
        "user_prompt": user_p,
        "max_new_tokens": 1024,
    }


def score_oss50_lightweight(raw_output: str, scenario: dict[str, Any]) -> dict[str, Any]:
    """Deterministic structural & fact-coverage scorer for oss50 (zero GPU cost)."""
    txt = raw_output or ""
    blocks = FENCE_RE.findall(txt)
    facts = scenario.get("fact_checks") or []
    hit = 0
    for f in facts:
        file_ref = str(f.get("file") or "")
        rule_ref = str(f.get("rule_id") or "")
        if (file_ref and Path(file_ref).name in txt) or (rule_ref and rule_ref in txt):
            hit += 1
    fact_cov = hit / max(len(facts), 1)
    return {
        "n_code_blocks": len(blocks),
        "has_code_block": len(blocks) > 0,
        "fact_coverage": round(fact_cov, 4),
        "char_len": len(txt),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel CPU Offline Verifier & Next-Turn EGR Prompt Builder")
    ap.add_argument("--raw-jsonl", type=str, required=True, help="Raw vLLM/Proxy burst output JSONL")
    ap.add_argument("--realcve-manifest", type=str, default=str(P3_DIR / "data/realcve25_manifest.json"))
    ap.add_argument("--snapshot-root", type=str, default=str(P3_DIR / "data/realcve_snapshots"))
    ap.add_argument("--exec80-tasks", type=str, default=str(P3_DIR / "data/exec80_tasks_portable.json"))
    ap.add_argument("--oss50-file", type=str, default=str(P3_DIR / "data/heldout_50_real_oss.json"))
    ap.add_argument("--scored-dir", type=str, default=str(P3_DIR / "results/scored"))
    ap.add_argument("--egr-out-dir", type=str, default=str(P3_DIR / "data/egr_prompts"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()

    raw_path = Path(args.raw_jsonl)
    rows = [json.loads(ln) for ln in raw_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise SystemExit(f"Empty raw JSONL: {raw_path}")

    tag = rows[0]["tag"]
    turn = int(rows[0].get("turn", 1))

    rc_tasks = {t["task_id"]: t for t in json.loads(Path(args.realcve_manifest).read_text(encoding="utf-8"))["tasks"]}
    exec_tasks = {t["task_id"]: t for t in json.loads(Path(args.exec80_tasks).read_text(encoding="utf-8"))}
    oss_tasks = {s["scenario_id"]: s for s in json.loads(Path(args.oss50_file).read_text(encoding="utf-8"))}
    snap_root = Path(args.snapshot_root)

    def _eval_row(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        suite = row["suite"]
        tid = row["task_id"]
        cands = [c["text"] for c in (row.get("candidates") or [])] or [row.get("output", "")]

        if suite.startswith("realcve") and tid in rc_tasks:
            task = rc_tasks[tid]
            cand_res = [verify_realcve_candidate(task, snap_root, c) for c in cands]
            pass1 = bool(cand_res[0]["passed"])
            best_k = any(r["passed"] for r in cand_res)
            scored = {**row, "pass_at_1": pass1, "best_of_k_pass": best_k, "k": len(cands), "candidate_results": cand_res}
            nxt = None if best_k else build_next_turn_prompt(suite, task, cands[0], cand_res[0], turn + 1)
            return scored, nxt

        if suite == "exec80" and tid in exec_tasks:
            task = exec_tasks[tid]
            cand_res = [verify_exec80_candidate(task, c) for c in cands]
            pass1 = bool(cand_res[0]["exec_pass"])
            best_k = any(r["exec_pass"] for r in cand_res)
            comp1 = bool(cand_res[0]["compile_pass"])
            scored = {
                **row,
                "compile_pass_at_1": comp1,
                "pass_at_1": pass1,
                "best_of_k_pass": best_k,
                "k": len(cands),
                "candidate_results": cand_res,
            }
            nxt = None if best_k else build_next_turn_prompt("exec80", task, cands[0], cand_res[0], turn + 1)
            return scored, nxt

        if suite == "oss50" and tid in oss_tasks:
            sc = score_oss50_lightweight(cands[0], oss_tasks[tid])
            return {**row, "oss50_metrics": sc}, None

        return {**row, "skipped": True}, None

    scored_rows: list[dict[str, Any]] = []
    next_egr_prompts: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for sc_row, nxt in pool.map(_eval_row, rows):
            scored_rows.append(sc_row)
            if nxt is not None:
                next_egr_prompts.append(nxt)

    scored_dir = Path(args.scored_dir)
    egr_dir = Path(args.egr_out_dir)
    scored_dir.mkdir(parents=True, exist_ok=True)
    egr_dir.mkdir(parents=True, exist_ok=True)

    scored_out = scored_dir / f"{tag}_turn{turn}_scored.jsonl"
    scored_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in scored_rows) + "\n", encoding="utf-8")

    egr_out = egr_dir / f"{tag}_turn{turn + 1}.jsonl"
    if next_egr_prompts:
        egr_out.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in next_egr_prompts) + "\n", encoding="utf-8")

    # Compute concise per-suite summary
    summary: dict[str, Any] = {"tag": tag, "turn": turn, "n_next_egr_prompts": len(next_egr_prompts)}
    for suite_name in ("realcve25", "realcve30", "exec80"):
        sub = [r for r in scored_rows if r["suite"] == suite_name]
        if sub:
            p1 = sum(1 for r in sub if r.get("pass_at_1"))
            bk = sum(1 for r in sub if r.get("best_of_k_pass"))
            summary[suite_name] = {
                "n": len(sub),
                "pass_at_1": p1,
                "pass_at_1_rate": round(p1 / len(sub), 4),
                "best_of_k": bk,
                "best_of_k_rate": round(bk / len(sub), 4),
            }
    oss_sub = [r for r in scored_rows if r["suite"] == "oss50"]
    if oss_sub:
        summary["oss50"] = {
            "n": len(oss_sub),
            "mean_fact_coverage": round(sum(r["oss50_metrics"]["fact_coverage"] for r in oss_sub) / len(oss_sub), 4),
            "code_block_rate": round(sum(1 for r in oss_sub if r["oss50_metrics"]["has_code_block"]) / len(oss_sub), 4),
        }

    sum_path = scored_dir / f"{tag}_turn{turn}_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
