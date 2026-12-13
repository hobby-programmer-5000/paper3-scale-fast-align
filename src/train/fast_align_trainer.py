"""Literature-Backed Fast Alignment Trainer for 14B-32B Local Models (Paper 3).

Combines five peer-reviewed speed & convergence accelerators into one controlled ablation harness:
  1. Monolithic 1-Stage ORPO (Hong et al., EMNLP 2024) — eliminates Stage-1 SFT + reference model.
  2. Reference-Free SimPO (Meng et al., NeurIPS 2024) — eliminates reference forward passes.
  3. LoRA+ Asymmetric LR (Hayou et al., 2024; arXiv:2402.12354) — lr_B = ratio * lr_A (default 16x).
  4. PiSSA SVD Init (Meng et al., NeurIPS 2024) — principal singular vector init for fast convergence.
  5. Liger Kernel Triton Fusion (Hsu et al., 2024) + precompute_ref_log_probs=True for Q-DRPO.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

P3_DIR = Path(__file__).resolve().parents[2]
MODELS_OUT = P3_DIR / "models"
RESULTS_OUT = P3_DIR / "results"
LEDGER_PATH = RESULTS_OUT / "train_runs_ledger.json"

DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_loraplus_param_groups(
    model: torch.nn.Module,
    base_lr: float,
    lr_ratio: float = 16.0,
    weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Build LoRA+ parameter groups (Hayou et al., 2024): lora_B gets `lr_ratio * base_lr`."""
    group_a: list[torch.nn.Parameter] = []
    group_b: list[torch.nn.Parameter] = []
    group_other: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_B" in name or ".lora_B." in name:
            group_b.append(param)
        elif "lora_A" in name or ".lora_A." in name:
            group_a.append(param)
        else:
            group_other.append(param)

    groups: list[dict[str, Any]] = []
    if group_a:
        groups.append({"params": group_a, "lr": float(base_lr), "weight_decay": weight_decay, "name": "lora_A"})
    if group_b:
        groups.append(
            {
                "params": group_b,
                "lr": float(base_lr) * float(lr_ratio),
                "weight_decay": weight_decay,
                "name": "lora_B",
            }
        )
    if group_other:
        groups.append({"params": group_other, "lr": float(base_lr), "weight_decay": weight_decay, "name": "other"})
    return groups


def build_lora_config(
    *,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    init_method: str = "pissa_niter_4",
    target_modules: list[str] | None = None,
) -> Any:
    """Create PEFT LoraConfig supporting PiSSA fast SVD init or standard Gaussian init."""
    from peft import LoraConfig

    init_arg: Any = True if init_method in ("gaussian", "default", "") else init_method
    return LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules or list(DEFAULT_TARGET_MODULES),
        init_lora_weights=init_arg,
    )


def format_pref_dataset(rows: list[dict[str, Any]]) -> Any:
    """Format normalized preference JSONL into TRL chat-message dataset."""
    from datasets import Dataset

    formatted = []
    for r in rows:
        raw_p = r["prompt"]
        if isinstance(raw_p, list):
            prompt_msgs = raw_p
        else:
            sys_p = r.get("system_prompt") or "You are a senior defensive application security engineer."
            prompt_msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": str(raw_p)},
            ]
        formatted.append(
            {
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": r["chosen"]}],
                "rejected": [{"role": "assistant", "content": r["rejected"]}],
            }
        )
    return Dataset.from_list(formatted)


def format_sft_dataset(rows: list[dict[str, Any]], tokenizer: Any) -> Any:
    from datasets import Dataset

    texts = []
    for r in rows:
        if "messages" in r:
            msgs = r["messages"]
        else:
            sys_p = r.get("system_prompt") or "You are a senior defensive application security engineer."
            user_p = r.get("prompt") or r.get("instruction") or ""
            asst_p = r.get("response") or r.get("chosen") or r.get("output") or ""
            msgs = [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": str(user_p)},
                {"role": "assistant", "content": str(asst_p)},
            ]
        txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        texts.append({"text": txt})
    return Dataset.from_list(texts)


def _try_enable_liger(model_id: str) -> bool:
    try:
        from liger_kernel.transformers import (
            apply_liger_kernel_to_gemma2,
            apply_liger_kernel_to_mistral,
            apply_liger_kernel_to_qwen2,
        )

        low = model_id.lower()
        if "qwen" in low:
            apply_liger_kernel_to_qwen2()
            return True
        if "mistral" in low or "devstral" in low:
            apply_liger_kernel_to_mistral()
            return True
        if "gemma" in low:
            apply_liger_kernel_to_gemma2()
            return True
    except Exception as exc:
        print(f"[liger] graceful fallback (not applied): {exc}", flush=True)
    return False


def _filter_kwargs(cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kwargs.items() if k in sig}


def _create_optimizer(model: torch.nn.Module, lr: float, lora_plus_ratio: float, weight_decay: float) -> Any:
    groups = build_loraplus_param_groups(model, base_lr=lr, lr_ratio=lora_plus_ratio, weight_decay=weight_decay)
    use_fused = torch.cuda.is_available()
    try:
        return torch.optim.AdamW(groups, lr=lr, fused=use_fused)
    except Exception:
        return torch.optim.AdamW(groups, lr=lr)


def _record_ledger(run_name: str, summary: dict[str, Any]) -> None:
    RESULTS_OUT.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8")) if LEDGER_PATH.exists() else {}
    ledger[run_name] = summary
    LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    t0 = time.perf_counter()
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
    liger_applied = _try_enable_liger(args.base_model) if args.use_liger else False

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        )
        if args.load_in_4bit
        else None
    )
    try:
        import flash_attn as _fa  # noqa: F401
        attn_impl = "flash_attention_2" if use_bf16 else "sdpa"
    except ImportError:
        attn_impl = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_cfg,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_checkpointing)

    out_dir = MODELS_OUT / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(Path(args.dataset))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Branch 1: Stage-1 SFT (used for NF4 Snap-Back diagnostic & Q-DRPO anchor)
    if args.algo == "sft_stage1":
        eff_init = "gaussian" if (args.load_in_4bit and args.init_method.startswith("pissa")) else args.init_method
        peft_cfg = build_lora_config(r=args.lora_r, lora_alpha=args.lora_alpha, init_method=eff_init)
        model = get_peft_model(model, peft_cfg)
        train_ds = format_sft_dataset(rows, tokenizer)
        opt = _create_optimizer(model, args.lr, args.lora_plus_ratio, args.weight_decay)
        cfg = SFTConfig(
            **_filter_kwargs(
                SFTConfig,
                {
                    "output_dir": str(out_dir),
                    "num_train_epochs": args.epochs,
                    "per_device_train_batch_size": args.batch_size,
                    "gradient_accumulation_steps": args.grad_accum,
                    "learning_rate": args.lr,
                    "bf16": use_bf16,
                    "fp16": torch.cuda.is_available() and not use_bf16,
                    "max_length": args.max_length,
                    "packing": args.packing,
                    "gradient_checkpointing": args.grad_checkpointing,
                    "use_liger_kernel": args.use_liger,
                    "logging_steps": 1,
                    "save_strategy": "no",
                    "seed": args.seed,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "report_to": "none",
                },
            )
        )
        trainer = SFTTrainer(
            model=model,
            args=cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
            optimizers=(opt, None),
        )
        res = trainer.train()
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

    # Branch 2: Monolithic 1-Stage ORPO (EMNLP 2024 — zero Stage-1 SFT, zero ref model)
    elif args.algo == "orpo":
        try:
            from trl import ORPOConfig, ORPOTrainer
        except ImportError:
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer

        eff_init = "gaussian" if (args.load_in_4bit and args.init_method.startswith("pissa")) else args.init_method
        peft_cfg = build_lora_config(r=args.lora_r, lora_alpha=args.lora_alpha, init_method=eff_init)
        model = get_peft_model(model, peft_cfg)
        pissa_init_dir = None
        if eff_init.startswith("pissa"):
            pissa_init_dir = out_dir / "_pissa_init"
            model.save_pretrained(str(pissa_init_dir))
        train_ds = format_pref_dataset(rows)
        opt = _create_optimizer(model, args.lr, args.lora_plus_ratio, args.weight_decay)
        cfg = ORPOConfig(
            **_filter_kwargs(
                ORPOConfig,
                {
                    "output_dir": str(out_dir),
                    "beta": args.beta,
                    "num_train_epochs": args.epochs,
                    "per_device_train_batch_size": args.batch_size,
                    "gradient_accumulation_steps": args.grad_accum,
                    "learning_rate": args.lr,
                    "bf16": use_bf16,
                    "fp16": torch.cuda.is_available() and not use_bf16,
                    "max_length": args.max_length,
                    "max_prompt_length": args.max_length // 2,
                    "gradient_checkpointing": args.grad_checkpointing,
                    "use_liger_kernel": args.use_liger,
                    "logging_steps": 1,
                    "save_strategy": "no",
                    "seed": args.seed,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "report_to": "none",
                },
            )
        )
        trainer = ORPOTrainer(
            model=model,
            args=cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
            optimizers=(opt, None),
        )
        res = trainer.train()
        if pissa_init_dir is not None:
            model.save_pretrained(str(out_dir), path_initial_model_for_weight_conversion=str(pissa_init_dir))
        else:
            model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

    # Branch 3: Reference-Free SimPO (NeurIPS 2024 — zero ref forward passes)
    elif args.algo == "simpo":
        try:
            from trl import CPOConfig, CPOTrainer
        except ImportError:
            from trl.experimental.cpo import CPOConfig, CPOTrainer

        if args.stage1_adapter:
            model = PeftModel.from_pretrained(model, args.stage1_adapter, is_trainable=True)
        else:
            eff_init = "gaussian" if (args.load_in_4bit and args.init_method.startswith("pissa")) else args.init_method
            peft_cfg = build_lora_config(r=args.lora_r, lora_alpha=args.lora_alpha, init_method=eff_init)
            model = get_peft_model(model, peft_cfg)
        train_ds = format_pref_dataset(rows)
        opt = _create_optimizer(model, args.lr, args.lora_plus_ratio, args.weight_decay)
        cfg = CPOConfig(
            **_filter_kwargs(
                CPOConfig,
                {
                    "output_dir": str(out_dir),
                    "loss_type": "simpo",
                    "cpo_alpha": args.sft_weight,
                    "simpo_gamma": args.simpo_gamma,
                    "beta": args.beta,
                    "num_train_epochs": args.epochs,
                    "per_device_train_batch_size": args.batch_size,
                    "gradient_accumulation_steps": args.grad_accum,
                    "learning_rate": args.lr,
                    "bf16": use_bf16,
                    "fp16": torch.cuda.is_available() and not use_bf16,
                    "max_length": args.max_length,
                    "max_prompt_length": args.max_length // 2,
                    "gradient_checkpointing": args.grad_checkpointing,
                    "use_liger_kernel": args.use_liger,
                    "logging_steps": 1,
                    "save_strategy": "no",
                    "seed": args.seed,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "report_to": "none",
                },
            )
        )
        trainer = CPOTrainer(
            model=model,
            args=cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
            optimizers=(opt, None),
        )
        res = trainer.train()
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))

    # Branch 4: Fast Zero-Merge Q-DRPO with precompute_ref_log_probs=True (2x faster!)
    elif args.algo in ("qdrpo_cloned", "naive_4bit_merge"):
        if not args.stage1_adapter:
            raise ValueError(f"--stage1-adapter is required for --algo {args.algo}")
        if args.algo == "naive_4bit_merge":
            merged = PeftModel.from_pretrained(model, args.stage1_adapter).merge_and_unload()
            peft_cfg = build_lora_config(r=args.lora_r, lora_alpha=args.lora_alpha, init_method="gaussian")
            model = get_peft_model(merged, peft_cfg)
        else:
            # Zero-Merge Q-DRPO Cloned-Ref: untouched 4-bit base + trainable "default" Stage-1 adapter.
            # TRL >= 1.19 automatically clones "default" -> frozen "ref" inside DPOTrainer.__init__;
            # for older TRL (< 1.19) that expects `ref_adapter_name`, load "ref" only if DPOConfig supports it.
            model = PeftModel.from_pretrained(model, args.stage1_adapter, adapter_name="default", is_trainable=True)
            if "ref_adapter_name" in inspect.signature(DPOConfig.__init__).parameters:
                model.load_adapter(args.stage1_adapter, adapter_name="ref", is_trainable=False)
            model.set_adapter("default")

        train_ds = format_pref_dataset(rows)
        opt = _create_optimizer(model, args.lr, args.lora_plus_ratio, args.weight_decay)
        loss_types = ["sigmoid", "sft"] if args.sft_weight > 0 else ["sigmoid"]
        loss_weights = [1.0, float(args.sft_weight)] if args.sft_weight > 0 else [1.0]
        cfg = DPOConfig(
            **_filter_kwargs(
                DPOConfig,
                {
                    "output_dir": str(out_dir),
                    "beta": args.beta,
                    "loss_type": loss_types,
                    "loss_weights": loss_weights,
                    "num_train_epochs": args.epochs,
                    "per_device_train_batch_size": args.batch_size,
                    "gradient_accumulation_steps": args.grad_accum,
                    "learning_rate": args.lr,
                    "bf16": use_bf16,
                    "fp16": torch.cuda.is_available() and not use_bf16,
                    "max_length": args.max_length,
                    "gradient_checkpointing": args.grad_checkpointing,
                    "precompute_ref_log_probs": True,
                    "model_adapter_name": "default" if args.algo == "qdrpo_cloned" else None,
                    "ref_adapter_name": "ref" if args.algo == "qdrpo_cloned" else None,
                    "logging_steps": 1,
                    "save_strategy": "no",
                    "seed": args.seed,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "report_to": "none",
                },
            )
        )
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=cfg,
            train_dataset=train_ds,
            processing_class=tokenizer,
            optimizers=(opt, None),
        )
        res = trainer.train()
        if args.algo == "qdrpo_cloned" and "ref" in model.peft_config:
            model.delete_adapter("ref")
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
    else:
        raise ValueError(f"Unsupported --algo: {args.algo}")

    wall_sec = time.perf_counter() - t0
    peak_vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logs = [x for x in getattr(trainer.state, "log_history", []) if "loss" in x]
    summary = {
        "run_name": args.run_name,
        "algo": args.algo,
        "base_model": args.base_model,
        "stage1_adapter": args.stage1_adapter,
        "dataset": str(args.dataset),
        "n_rows": len(rows),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_plus_ratio": args.lora_plus_ratio,
        "init_method": args.init_method,
        "use_liger": liger_applied,
        "load_in_4bit": args.load_in_4bit,
        "trainable_params": trainable,
        "global_step": int(getattr(res, "global_step", 0)),
        "train_loss": round(float(getattr(res, "training_loss", 0.0)), 4),
        "first_loss": round(float(logs[0]["loss"]), 4) if logs else None,
        "last_loss": round(float(logs[-1]["loss"]), 4) if logs else None,
        "wall_time_s": round(wall_sec, 2),
        "est_gpu_usd": round((wall_sec / 3600.0) * args.hourly_rate_usd, 4),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "seed": args.seed,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "p3_train_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _record_ledger(args.run_name, summary)
    print(f"[fast-align] DONE {args.run_name}: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper 3 Fast-Alignment Trainer (ORPO/SimPO/Q-DRPO + LoRA+ + PiSSA + Liger)")
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--algo", type=str, required=True, choices=["sft_stage1", "orpo", "simpo", "qdrpo_cloned", "naive_4bit_merge"])
    ap.add_argument("--base-model", type=str, required=True)
    ap.add_argument("--stage1-adapter", type=str, default="")
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.2, help="ORPO/SimPO/DPO beta (0.1-0.3 for ORPO, 2.0 for SimPO/Q-DRPO)")
    ap.add_argument("--simpo-gamma", type=float, default=0.5)
    ap.add_argument("--sft-weight", type=float, default=0.2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-plus-ratio", type=float, default=16.0)
    ap.add_argument("--init-method", type=str, default="pissa_niter_4", choices=["pissa_niter_4", "pissa", "gaussian"])
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--use-liger", action="store_true")
    ap.add_argument("--packing", action="store_true")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--hourly-rate-usd", type=float, default=1.99)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
