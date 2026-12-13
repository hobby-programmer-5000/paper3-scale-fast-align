"""Export self-contained offline prompt, training, and adapter bundles for RunPod (0 GPU seconds).

Reads frozen artifacts from Paper 1 (`defensive-tds-mvp`) and Paper 2 (`paper2-qdrpo-egrtrain`)
without modifying either archived repository, and produces portable Linux-ready JSONL bundles
under `paper3-scale-fast-align/data/` and `paper3-scale-fast-align/adapters/`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

P3_DIR = Path(__file__).resolve().parents[2]
RESEARCH_ROOT = P3_DIR.parent
P2_DIR = RESEARCH_ROOT / "paper2-qdrpo-egrtrain"
V4_DIR = RESEARCH_ROOT / "defensive-tds-mvp"

sys.path.insert(0, str(V4_DIR))
sys.path.insert(0, str(P2_DIR / "src/realcve"))

from paper_study.exec80_bench import get_exec80_tasks  # noqa: E402
from paper_study.executable_patch_bench import EXEC_PATCH_SYSTEM_PROMPT  # noqa: E402
from paper_study.rlvr_en import TEACHER_SYSTEM_PROMPT_EN  # noqa: E402
from patch_apply import SYSTEM_PROMPT as REALCVE_SYSTEM_PROMPT  # noqa: E402
from patch_apply import build_realcve_prompt  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def export_prompts(data_dir: Path) -> dict[str, Any]:
    # 1. RealCVE-25 Turn-1 prompts (byte-for-byte compatible with Paper 2)
    rc_manifest_src = P2_DIR / "data/realcve25_manifest.json"
    rc_manifest = json.loads(rc_manifest_src.read_text(encoding="utf-8"))
    rc_tasks = rc_manifest["tasks"]

    rc_prompts: list[dict[str, Any]] = []
    for t in rc_tasks:
        rc_prompts.append(
            {
                "suite": "realcve25",
                "task_id": t["task_id"],
                "cve_id": t["cve_id"],
                "ecosystem": t["ecosystem"],
                "repo": t["repo"],
                "is_multi_file_patch": bool(t.get("is_multi_file_patch")),
                "system_prompt": REALCVE_SYSTEM_PROMPT,
                "user_prompt": build_realcve_prompt(t),
                "max_new_tokens": 4096,
            }
        )

    # Save portable copy of RealCVE-25 manifest + Rust candidates for Linux build
    (data_dir / "realcve25_manifest.json").write_text(
        json.dumps(rc_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    c3 = json.loads((P2_DIR / "data/realcve_candidates_p3.json").read_text(encoding="utf-8"))
    rust_cands = c3.get("rust", []) if isinstance(c3, dict) else []
    (data_dir / "realcve_rust_candidates.json").write_text(
        json.dumps({"rust": rust_cands}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. exec80 Turn-1 prompts + standalone portable tasks (exact v4.0/Paper 2 prompts & tests)
    exec_tasks = get_exec80_tasks()
    exec_prompts: list[dict[str, Any]] = []
    exec_portable_rows: list[dict[str, Any]] = []
    for t in exec_tasks:
        exec_prompts.append(
            {
                "suite": "exec80",
                "task_id": t.task_id,
                "stack": t.stack,
                "lang": t.lang,
                "rule_id": t.rule_id,
                "filename": t.filename,
                "system_prompt": EXEC_PATCH_SYSTEM_PROMPT,
                "user_prompt": t.build_prompt(),
                "max_new_tokens": 1024,
            }
        )
        exec_portable_rows.append(
            {
                "task_id": t.task_id,
                "stack": t.stack,
                "lang": t.lang,
                "rule_id": t.rule_id,
                "title": t.title,
                "filename": t.filename,
                "vulnerable_code": t.vulnerable_code,
                "reference_patch": t.reference_patch,
                "test_filename": t.test_filename,
                "test_code": t.test_code,
                "finding_message": t.finding_message,
            }
        )

    # 3. oss50 Turn-1 prompts (exact Paper 1/2 heldout_50_real_oss.json)
    oss_src = V4_DIR / "paper_study/data/heldout_50_real_oss.json"
    oss_scenarios = json.loads(oss_src.read_text(encoding="utf-8"))
    (data_dir / "heldout_50_real_oss.json").write_text(
        json.dumps(oss_scenarios, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    oss_prompts: list[dict[str, Any]] = []
    for sc in oss_scenarios:
        oss_prompts.append(
            {
                "suite": "oss50",
                "task_id": sc["scenario_id"],
                "stack": sc["stack"],
                "repo": sc.get("repo", ""),
                "system_prompt": TEACHER_SYSTEM_PROMPT_EN,
                "user_prompt": sc["prompt"],
                "max_new_tokens": 1024,
            }
        )

    # Write individual and unified Turn-1 burst files
    hashes = {
        "prompts_turn1_realcve25.jsonl": _write_jsonl(data_dir / "prompts_turn1_realcve25.jsonl", rc_prompts),
        "prompts_turn1_exec80.jsonl": _write_jsonl(data_dir / "prompts_turn1_exec80.jsonl", exec_prompts),
        "prompts_turn1_oss50.jsonl": _write_jsonl(data_dir / "prompts_turn1_oss50.jsonl", oss_prompts),
        "prompts_turn1_all.jsonl": _write_jsonl(
            data_dir / "prompts_turn1_all.jsonl", rc_prompts + exec_prompts + oss_prompts
        ),
        "exec80_tasks_portable.json": hashlib.sha256(
            json.dumps(exec_portable_rows, indent=2, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
    }
    (data_dir / "exec80_tasks_portable.json").write_text(
        json.dumps(exec_portable_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return {
        "counts": {
            "realcve25": len(rc_prompts),
            "rust_candidates": len(rust_cands),
            "exec80": len(exec_prompts),
            "oss50": len(oss_prompts),
            "turn1_total": len(rc_prompts) + len(exec_prompts) + len(oss_prompts),
        },
        "sha256": hashes,
    }


def export_training_data(data_dir: Path) -> dict[str, Any]:
    sft_src = V4_DIR / "paper_study/data/ds_sft_multitask_v3.jsonl"
    pref_src = V4_DIR / "paper_study/data/ds_v3_dual_q3_s42.jsonl"

    sft_rows = [json.loads(ln) for ln in sft_src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pref_rows = [json.loads(ln) for ln in pref_src.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Normalize preference rows with explicit system_prompt so ORPO/SimPO/Q-DRPO are 100% standalone
    norm_pref: list[dict[str, Any]] = []
    for r in pref_rows:
        norm_pref.append(
            {
                "prompt": r["prompt"],
                "system_prompt": r.get("system_prompt") or TEACHER_SYSTEM_PROMPT_EN,
                "chosen": r["chosen"],
                "rejected": r["rejected"],
                "meta": {k: v for k, v in r.items() if k not in ("prompt", "system_prompt", "chosen", "rejected")},
            }
        )

    h_sft = _write_jsonl(data_dir / "train_sft_264.jsonl", sft_rows)
    h_pref = _write_jsonl(data_dir / "train_pref_121.jsonl", norm_pref)
    return {
        "counts": {"sft": len(sft_rows), "pref": len(norm_pref)},
        "sha256": {"train_sft_264.jsonl": h_sft, "train_pref_121.jsonl": h_pref},
    }


def export_paper2_adapters(adapters_dir: Path) -> list[str]:
    copied: list[str] = []
    for name in ("Q3_qdrpo_residual_stack", "Q3_qdrpo_cloned_ref"):
        src = P2_DIR / "models" / name
        dst = adapters_dir / name
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            copied.append(name)
    return copied


def main() -> None:
    data_dir = P3_DIR / "data"
    adapters_dir = P3_DIR / "adapters"
    data_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    p_info = export_prompts(data_dir)
    t_info = export_training_data(data_dir)
    a_info = export_paper2_adapters(adapters_dir)

    manifest = {
        "prompts": p_info,
        "training": t_info,
        "adapters_copied": a_info,
    }
    (data_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
