"""Offline Unit & Invariant Test Suite for Paper 3 (0 GPU seconds required).

Runs cleanly under BOTH `pytest` and `python -m unittest -v` (zero extra test dependencies).
Validates every critical component before spending any RunPod GPU budget:
  1. Exported offline prompt, training, and Paper 2 adapter bundle integrity (155 prompts, 264 SFT, 121 pref).
  2. Exact Proxy-Tuning math (`alpha=0` identity, `alpha>0` logit shift, vocab-size mismatch safety).
  3. LoRA+ asymmetric parameter group separation (`lr_B == 16.0 * lr_A`).
  4. NF4 Snap-Back Erasure pure-tensor audit metrics (100% unchanged nibbles -> QNSR=1.0, cos=0.0).
  5. Offline verifier patch application, live Python `exec80` reference PASS vs vulnerable FAIL,
     and Turn-2 EGR prompt generation.
  6. Exact two-sided McNemar p-values & Wilson 95% confidence intervals.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

P3_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3_DIR / "src"))

from analysis.compute_p3_stats import exact_mcnemar_two_sided, wilson_ci  # noqa: E402
from eval.offline_verify_and_build_egr import (  # noqa: E402
    apply_search_replace_to_dir,
    build_next_turn_prompt,
    verify_exec80_candidate,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestPaper3Pipeline(unittest.TestCase):
    def test_offline_bundle_counts_and_adapters(self) -> None:
        manifest = json.loads((P3_DIR / "data/bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["prompts"]["counts"]["realcve25"], 25)
        self.assertEqual(manifest["prompts"]["counts"]["exec80"], 80)
        self.assertEqual(manifest["prompts"]["counts"]["oss50"], 50)
        self.assertEqual(manifest["prompts"]["counts"]["turn1_total"], 155)
        self.assertGreaterEqual(manifest["prompts"]["counts"]["rust_candidates"], 5)
        self.assertEqual(manifest["training"]["counts"]["sft"], 264)
        self.assertEqual(manifest["training"]["counts"]["pref"], 121)

        all_prompts = [
            json.loads(ln)
            for ln in (P3_DIR / "data/prompts_turn1_all.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(all_prompts), 155)
        self.assertTrue(all(p["system_prompt"] and p["user_prompt"] for p in all_prompts))

        for ad in ("Q3_qdrpo_residual_stack", "Q3_qdrpo_cloned_ref"):
            ad_dir = P3_DIR / "adapters" / ad
            self.assertTrue((ad_dir / "adapter_config.json").exists())
            self.assertTrue((ad_dir / "adapter_model.safetensors").exists())

    def test_models_registry_schema(self) -> None:
        reg = json.loads((P3_DIR / "configs/models_registry.json").read_text(encoding="utf-8"))
        self.assertEqual(len(reg["tier_h100_14b_35b"]), 8)
        self.assertEqual(len(reg["tier_h200_80b_125b"]), 3)
        tags = [m["tag"] for m in reg["tier_h100_14b_35b"] + reg["tier_h200_80b_125b"]]
        self.assertEqual(len(tags), len(set(tags)))

    @unittest.skipUnless(HAS_TORCH, "torch not installed in this interpreter")
    def test_proxy_tuning_math_and_vocab_alignment(self) -> None:
        from infer.proxy_tuning_generate import compute_proxy_logits

        torch.manual_seed(0)
        large = torch.randn(2, 16)
        small_tuned = torch.randn(2, 12)  # intentionally smaller vocab (like 3B vs 32B padding diff)
        small_base = torch.randn(2, 12)

        out0 = compute_proxy_logits(large, small_tuned, small_base, alpha=0.0)
        self.assertTrue(torch.equal(out0, large))

        out1 = compute_proxy_logits(large, small_tuned, small_base, alpha=1.5)
        expected_head = large[:, :12] + 1.5 * (small_tuned - small_base)
        self.assertTrue(torch.allclose(out1[:, :12], expected_head, atol=1e-6))
        self.assertTrue(torch.equal(out1[:, 12:], large[:, 12:]))

    @unittest.skipUnless(HAS_TORCH, "torch not installed in this interpreter")
    def test_loraplus_param_groups(self) -> None:
        from train.fast_align_trainer import build_loraplus_param_groups

        class DummyLoRAModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = torch.nn.Linear(8, 8)
                self.base.weight.requires_grad_(False)
                self.base.bias.requires_grad_(False)
                self.lora_A = torch.nn.Linear(8, 2, bias=False)
                self.lora_B = torch.nn.Linear(2, 8, bias=False)

        mod = DummyLoRAModule()
        groups = build_loraplus_param_groups(mod, base_lr=5e-5, lr_ratio=16.0)
        by_name = {g["name"]: g for g in groups}
        self.assertEqual(set(by_name.keys()), {"lora_A", "lora_B"})
        self.assertAlmostEqual(by_name["lora_A"]["lr"], 5e-5, places=10)
        self.assertAlmostEqual(by_name["lora_B"]["lr"], 5e-5 * 16.0, places=10)

    @unittest.skipUnless(HAS_TORCH, "torch not installed in this interpreter")
    def test_nf4_snapback_pure_math(self) -> None:
        from train.diagnose_nf4_scale import audit_linear4bit_snapback

        w0 = torch.ones(4, 4, dtype=torch.float64)
        dw = torch.full((4, 4), 0.01, dtype=torch.float64)
        raw = torch.zeros(8, dtype=torch.uint8)
        m = audit_linear4bit_snapback(w0, dw, w0.clone(), raw, raw.clone())
        self.assertAlmostEqual(m["qnsr"], 1.0, places=6)
        self.assertAlmostEqual(m["cosine_survival"], 0.0, places=6)
        self.assertAlmostEqual(m["unchanged_nibble_rate"], 1.0, places=6)

        raw2 = torch.full((8,), 0xFF, dtype=torch.uint8)
        m2 = audit_linear4bit_snapback(w0, dw, w0 + dw, raw, raw2)
        self.assertAlmostEqual(m2["qnsr"], 0.0, places=6)
        self.assertAlmostEqual(m2["cosine_survival"], 1.0, places=6)
        self.assertAlmostEqual(m2["unchanged_nibble_rate"], 0.0, places=6)

    def test_offline_patch_apply_and_exec80_live_python(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            (repo / "pkg").mkdir(parents=True)
            (repo / "pkg/auth.py").write_text("def check(a, b):\n    return a == b\n", encoding="utf-8")
            patch = (
                "FILE: pkg/auth.py\n"
                "<<<<<<< SEARCH\n"
                "    return a == b\n"
                "=======\n"
                "    import hmac\n"
                "    return hmac.compare_digest(a, b)\n"
                ">>>>>>> REPLACE\n"
            )
            ok, msg = apply_search_replace_to_dir(repo, ["pkg/auth.py"], patch)
            self.assertTrue(ok)
            self.assertEqual(msg, "OK")
            self.assertIn("hmac.compare_digest", (repo / "pkg/auth.py").read_text(encoding="utf-8"))

        # Check live Python exec80 task ONLY if pytest is importable in current interpreter
        try:
            import pytest as _pt  # noqa: F401

            has_pytest = True
        except ImportError:
            has_pytest = False

        tasks = json.loads((P3_DIR / "data/exec80_tasks_portable.json").read_text(encoding="utf-8"))
        py_task = next(t for t in tasks if t["lang"] == "python")
        if has_pytest:
            res_vuln = verify_exec80_candidate(py_task, f"```python\n{py_task['vulnerable_code']}\n```")
            self.assertTrue(res_vuln["compile_pass"])
            self.assertFalse(res_vuln["exec_pass"])

            res_ref = verify_exec80_candidate(py_task, f"```python\n{py_task['reference_patch']}\n```")
            self.assertTrue(res_ref["compile_pass"])
            self.assertTrue(res_ref["exec_pass"])

            egr_p = build_next_turn_prompt("exec80", py_task, py_task["vulnerable_code"], res_vuln, next_turn=2)
            self.assertEqual(egr_p["suite"], "exec80")
            self.assertEqual(egr_p["task_id"], py_task["task_id"])
            self.assertIn("Native Toolchain Diagnostic", egr_p["user_prompt"])

    def test_exact_mcnemar_and_wilson_ci(self) -> None:
        self.assertAlmostEqual(exact_mcnemar_two_sided(12, 0), 0.00048828125, places=10)
        self.assertEqual(exact_mcnemar_two_sided(0, 0), 1.0)
        lo, hi = wilson_ci(12, 25)
        self.assertTrue(0.29 <= lo <= 0.31)
        self.assertTrue(0.66 <= hi <= 0.68)


if __name__ == "__main__":
    unittest.main(verbosity=2)
