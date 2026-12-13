"""Scale-Up NF4 Snap-Back Erasure Diagnostic for 14B / 27B / 32B QLoRA Checkpoints.

Tests the theoretical scaling hypothesis from Paper 2:
  As model hidden dimension `d` grows (3B -> 14B -> 27B -> 32B), per-entry LoRA update
  magnitude |DeltaW_ij| shrinks relative to NF4 bin spacing, potentially making naive 4-bit
  `merge_and_unload()` snap-back erasure even MORE severe at 14B-32B scale.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

P3_DIR = Path(__file__).resolve().parents[2]


def audit_linear4bit_snapback(
    w_deq_before: torch.Tensor,
    delta_w: torch.Tensor,
    w_deq_after: torch.Tensor,
    raw_bytes_before: torch.Tensor,
    raw_bytes_after: torch.Tensor,
) -> dict[str, float]:
    """Pure tensor math for NF4 Snap-Back metrics (unit-testable offline without bitsandbytes)."""
    dw = delta_w.double()
    dw_norm = float(torch.linalg.norm(dw).item())
    w_norm = float(torch.linalg.norm(w_deq_before.double()).item())

    actual_change = w_deq_after.double() - w_deq_before.double()
    quant_err = actual_change - dw
    err_norm = float(torch.linalg.norm(quant_err).item())
    qnsr = err_norm / max(dw_norm, 1e-12)

    act_norm = float(torch.linalg.norm(actual_change).item())
    if act_norm < 1e-12 or dw_norm < 1e-12:
        cos_surv = 0.0
    else:
        cos_surv = float(torch.sum(actual_change * dw).item() / (act_norm * dw_norm))

    # Each uint8 byte holds two 4-bit NF4 nibbles
    b0 = raw_bytes_before.to(torch.uint8).view(-1)
    b1 = raw_bytes_after.to(torch.uint8).view(-1)
    lo_same = ((b0 & 0x0F) == (b1 & 0x0F)).float().mean().item()
    hi_same = (((b0 >> 4) & 0x0F) == ((b1 >> 4) & 0x0F)).float().mean().item()
    unchanged_nibble_rate = 0.5 * (lo_same + hi_same)

    return {
        "rel_dw_norm": dw_norm / max(w_norm, 1e-12),
        "qnsr": qnsr,
        "cosine_survival": cos_surv,
        "unchanged_nibble_rate": unchanged_nibble_rate,
    }


@torch.no_grad()
def run_nf4_scale_audit(base_model: str, adapter_dir: str, out_path: Path) -> dict[str, Any]:
    import bitsandbytes.functional as bnbF
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    t0 = time.perf_counter()
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=qcfg,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)

    per_proj: dict[str, list[dict[str, float]]] = defaultdict(list)
    all_rows: list[dict[str, Any]] = []

    for name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {})):
            continue
        base_layer = getattr(mod, "base_layer", None)
        if base_layer is None or not hasattr(base_layer, "weight") or not hasattr(base_layer.weight, "quant_state"):
            continue

        qstate = base_layer.weight.quant_state
        raw_before = base_layer.weight.data.detach().clone()
        w_before = bnbF.dequantize_4bit(raw_before, qstate).float()

        A = mod.lora_A["default"].weight.detach().float()
        B = mod.lora_B["default"].weight.detach().float()
        scaling = float(mod.scaling["default"])
        delta_w = scaling * (B @ A)

        raw_after, qstate_after = bnbF.quantize_4bit(
            (w_before + delta_w).to(torch.bfloat16),
            blocksize=qstate.blocksize,
            compress_statistics=qstate.nested,
            quant_type=qstate.quant_type,
        )
        w_after = bnbF.dequantize_4bit(raw_after, qstate_after).float()

        metrics = audit_linear4bit_snapback(w_before, delta_w, w_after, raw_before, raw_after)
        proj = name.split(".")[-1]
        per_proj[proj].append(metrics)
        all_rows.append({"module": name, "projection": proj, **metrics})

    def _agg(items: list[dict[str, float]]) -> dict[str, float]:
        n = max(len(items), 1)
        return {
            "n_modules": len(items),
            "mean_rel_dw_norm": round(sum(x["rel_dw_norm"] for x in items) / n, 6),
            "mean_qnsr": round(sum(x["qnsr"] for x in items) / n, 4),
            "pct_qnsr_gt_1": round(100.0 * sum(1 for x in items if x["qnsr"] > 1.0) / n, 2),
            "mean_cosine_survival": round(sum(x["cosine_survival"] for x in items) / n, 4),
            "mean_unchanged_nibble_pct": round(100.0 * sum(x["unchanged_nibble_rate"] for x in items) / n, 3),
        }

    report = {
        "base_model": base_model,
        "adapter_dir": adapter_dir,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "global": _agg(all_rows),
        "by_projection": {k: _agg(v) for k, v in sorted(per_proj.items())},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Scale-Up NF4 Snap-Back Erasure Diagnostic (14B/27B/32B)")
    ap.add_argument("--base-model", type=str, required=True)
    ap.add_argument("--adapter-dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    run_nf4_scale_audit(args.base_model, args.adapter_dir, Path(args.out))


if __name__ == "__main__":
    main()
