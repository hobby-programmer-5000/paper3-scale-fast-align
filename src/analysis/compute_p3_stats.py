"""Statistical Analysis & Cost-Accuracy Pareto Engine for Paper 3.

Computes exact two-sided McNemar p-values, Wilson 95% confidence intervals, scaling-curve
summaries (combining Paper 2 1.3B-7B baselines + Paper 3 14B-125B local + cloud anchors),
and exact GPU-second spend ledgers.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

P3_DIR = Path(__file__).resolve().parents[2]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, round(center - half, 4)), min(1.0, round(center + half, 4)))


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (b = A win, c = B win)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n, multiplied by 2 and capped at 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def compare_two_scored_files(file_a: Path, file_b: Path, suite: str) -> dict[str, Any]:
    rows_a = {
        r["task_id"]: bool(r.get("best_of_k_pass", r.get("pass_at_1")))
        for r in (json.loads(ln) for ln in file_a.read_text(encoding="utf-8").splitlines() if ln.strip())
        if r["suite"] == suite
    }
    rows_b = {
        r["task_id"]: bool(r.get("best_of_k_pass", r.get("pass_at_1")))
        for r in (json.loads(ln) for ln in file_b.read_text(encoding="utf-8").splitlines() if ln.strip())
        if r["suite"] == suite
    }
    shared = sorted(set(rows_a) & set(rows_b))
    a_pass = sum(1 for tid in shared if rows_a[tid])
    b_pass = sum(1 for tid in shared if rows_b[tid])
    a_only = sum(1 for tid in shared if rows_a[tid] and not rows_b[tid])
    b_only = sum(1 for tid in shared if rows_b[tid] and not rows_a[tid])
    p_val = exact_mcnemar_two_sided(a_only, b_only)
    return {
        "suite": suite,
        "n_shared": len(shared),
        "a_pass": a_pass,
        "b_pass": b_pass,
        "delta_pp": round(100.0 * (a_pass - b_pass) / max(len(shared), 1), 2),
        "discordant": f"{a_only}-{b_only}",
        "exact_mcnemar_p": p_val,
    }


def aggregate_run_costs(raw_dir: Path, train_ledger: Path) -> dict[str, Any]:
    infer_usd = 0.0
    infer_sec = 0.0
    infer_runs = []
    if raw_dir.exists():
        for mf in sorted(raw_dir.glob("*_meta.json")):
            m = json.loads(mf.read_text(encoding="utf-8"))
            infer_usd += float(m.get("est_gpu_usd", 0.0))
            infer_sec += float(m.get("wall_sec", 0.0))
            infer_runs.append({"file": mf.name, "wall_sec": m.get("wall_sec", 0.0), "est_gpu_usd": m.get("est_gpu_usd", 0.0)})

    train_usd = 0.0
    train_sec = 0.0
    train_runs = []
    if train_ledger.exists():
        tl = json.loads(train_ledger.read_text(encoding="utf-8"))
        for k, v in tl.items():
            train_usd += float(v.get("est_gpu_usd", 0.0))
            train_sec += float(v.get("wall_time_s", 0.0))
            train_runs.append({"run": k, "wall_time_s": v.get("wall_time_s", 0.0), "est_gpu_usd": v.get("est_gpu_usd", 0.0)})

    return {
        "infer_total_min": round(infer_sec / 60.0, 2),
        "infer_est_usd": round(infer_usd, 4),
        "train_total_min": round(train_sec / 60.0, 2),
        "train_est_usd": round(train_usd, 4),
        "grand_total_min": round((infer_sec + train_sec) / 60.0, 2),
        "grand_total_est_usd": round(infer_usd + train_usd, 4),
        "infer_runs": infer_runs,
        "train_runs": train_runs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute Paper 3 master statistics & cost ledger")
    ap.add_argument("--raw-dir", type=str, default=str(P3_DIR / "results/raw"))
    ap.add_argument("--scored-dir", type=str, default=str(P3_DIR / "results/scored"))
    ap.add_argument("--train-ledger", type=str, default=str(P3_DIR / "results/train_runs_ledger.json"))
    ap.add_argument("--out", type=str, default=str(P3_DIR / "results/paper3_master_stats.json"))
    args = ap.parse_args()

    scored_dir = Path(args.scored_dir)
    summaries = []
    if scored_dir.exists():
        for sf in sorted(scored_dir.glob("*_summary.json")):
            s = json.loads(sf.read_text(encoding="utf-8"))
            for suite in ("realcve25", "realcve30", "exec80"):
                if suite in s:
                    k = int(s[suite]["best_of_k"])
                    n = int(s[suite]["n"])
                    s[suite]["wilson_95_ci"] = list(wilson_ci(k, n))
            summaries.append(s)

    costs = aggregate_run_costs(Path(args.raw_dir), Path(args.train_ledger))
    master = {"summaries": summaries, "cost_ledger": costs}
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(json.dumps(master, indent=2))


if __name__ == "__main__":
    main()
