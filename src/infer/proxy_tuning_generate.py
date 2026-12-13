"""Zero-Training 3B->32B Proxy-Tuning Generator (Liu et al., 2024; arXiv:2401.08565).

Steers an UNTRAINED large frozen model (e.g. Qwen2.5-Coder-32B-Instruct) at decoding time using
the logit delta between Paper 2's already-trained 3B Q-DRPO adapter and its untouched 3B base:

    z_proxy(t) = z_large(t) + alpha * (z_small_tuned(t) - z_small_base(t))

Memory efficiency: loads ONLY ONE copy of the 3B small base model + PEFT adapter, toggling
`disable_adapter()` to compute both `z_small_tuned` and `z_small_base` with independent KV caches.
Requires 0 seconds of 32B training!
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

P3_DIR = Path(__file__).resolve().parents[2]


def compute_proxy_logits(
    large_logits: torch.Tensor,
    small_tuned_logits: torch.Tensor,
    small_base_logits: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Exact Proxy-Tuning logit shift with safe vocabulary-size alignment.

    Args:
        large_logits:       [B, V_large]
        small_tuned_logits: [B, V_small]
        small_base_logits:  [B, V_small]
        alpha:              steering strength (alpha=0.0 is bit-exact untouched large model)
    """
    if alpha == 0.0:
        return large_logits
    v_common = min(large_logits.shape[-1], small_tuned_logits.shape[-1], small_base_logits.shape[-1])
    delta = (small_tuned_logits[..., :v_common] - small_base_logits[..., :v_common]).to(
        device=large_logits.device, dtype=large_logits.dtype
    )
    out = large_logits.clone()
    out[..., :v_common] = out[..., :v_common] + float(alpha) * delta
    return out


class ProxyStreamHelper:
    """Maintains synchronized incremental KV caches for both `small_tuned` and `small_base`."""

    def __init__(self, small_peft_model: Any, alpha: float = 1.0) -> None:
        self.small_model = small_peft_model
        self.alpha = float(alpha)
        self.tuned_pkv: Any = None
        self.base_pkv: Any = None
        self.prefilled: bool = False

    def reset(self) -> None:
        self.tuned_pkv = None
        self.base_pkv = None
        self.prefilled = False

    @torch.no_grad()
    def step_and_shift(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        large_next_logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.alpha == 0.0:
            return large_next_logits

        dev = next(self.small_model.parameters()).device
        if not self.prefilled:
            step_ids = input_ids.to(dev)
            step_mask = attention_mask.to(dev)
            self.prefilled = True
        else:
            step_ids = input_ids[:, -1:].to(dev)
            step_mask = attention_mask.to(dev)

        # 1. Expert (Paper 2 Q-DRPO adapter active)
        out_tuned = self.small_model(
            input_ids=step_ids,
            attention_mask=step_mask,
            past_key_values=self.tuned_pkv,
            use_cache=True,
        )
        self.tuned_pkv = out_tuned.past_key_values
        logits_tuned = out_tuned.logits[:, -1, :]

        # 2. Anti-expert (untouched 3B base via PEFT disable_adapter context)
        with self.small_model.disable_adapter():
            out_base = self.small_model(
                input_ids=step_ids,
                attention_mask=step_mask,
                past_key_values=self.base_pkv,
                use_cache=True,
            )
            self.base_pkv = out_base.past_key_values
            logits_base = out_base.logits[:, -1, :]

        return compute_proxy_logits(large_next_logits, logits_tuned, logits_base, alpha=self.alpha)


@torch.no_grad()
def greedy_generate_proxy_batch(
    large_model: Any,
    small_peft_model: Any,
    tokenizer: Any,
    rendered_prompts: list[str],
    *,
    max_new_tokens: int = 1024,
    alpha: float = 1.0,
) -> list[dict[str, Any]]:
    """Batched greedy decoding with exact Proxy-Tuning across large + small expert/anti-expert."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    enc = tokenizer(rendered_prompts, return_tensors="pt", padding=True)
    large_dev = next(large_model.parameters()).device
    input_ids = enc["input_ids"].to(large_dev)
    attention_mask = enc["attention_mask"].to(large_dev)
    prompt_len = input_ids.shape[1]
    batch_size = input_ids.shape[0]

    eos_ids = {tokenizer.eos_token_id}
    if getattr(large_model.config, "eos_token_id", None) is not None:
        cfg_eos = large_model.config.eos_token_id
        if isinstance(cfg_eos, (list, tuple)):
            eos_ids.update(cfg_eos)
        else:
            eos_ids.add(int(cfg_eos))

    helper = ProxyStreamHelper(small_peft_model, alpha=alpha)
    large_pkv = None
    finished = torch.zeros(batch_size, dtype=torch.bool, device=large_dev)
    generated_tokens: list[list[int]] = [[] for _ in range(batch_size)]

    for step in range(max_new_tokens):
        step_ids = input_ids if step == 0 else input_ids[:, -1:]
        out_large = large_model(
            input_ids=step_ids,
            attention_mask=attention_mask,
            past_key_values=large_pkv,
            use_cache=True,
        )
        large_pkv = out_large.past_key_values
        shifted_logits = helper.step_and_shift(input_ids, attention_mask, out_large.logits[:, -1, :])
        next_tok = torch.argmax(shifted_logits, dim=-1)
        next_tok = torch.where(finished, torch.full_like(next_tok, tokenizer.pad_token_id), next_tok)

        for i in range(batch_size):
            if not finished[i]:
                tid = int(next_tok[i].item())
                if tid in eos_ids:
                    finished[i] = True
                else:
                    generated_tokens[i].append(tid)

        if bool(finished.all()):
            break

        input_ids = torch.cat([input_ids, next_tok.unsqueeze(1)], dim=1)
        attention_mask = torch.cat(
            [attention_mask, (~finished).long().unsqueeze(1)],
            dim=1,
        )

    results = []
    for i in range(batch_size):
        text = tokenizer.decode(generated_tokens[i], skip_special_tokens=True)
        results.append(
            {
                "text": text,
                "input_tokens": int(enc["attention_mask"][i].sum().item()),
                "output_tokens": len(generated_tokens[i]),
                "prompt_padded_len": int(prompt_len),
            }
        )
    return results


def main() -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description="Zero-Training Proxy-Tuning Generator (3B Q-DRPO -> 32B)")
    ap.add_argument("--tag", type=str, default="PROXY_Q25_32B_BY_Q3_STACK")
    ap.add_argument("--large-model", type=str, default="Qwen/Qwen2.5-Coder-32B-Instruct")
    ap.add_argument("--small-base-model", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--small-adapter", type=str, default=str(P3_DIR / "adapters/Q3_qdrpo_residual_stack"))
    ap.add_argument("--prompts", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default=str(P3_DIR / "results/raw"))
    ap.add_argument("--turn", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--load-large-in-4bit", action="store_true", help="Load large base model in NF4 4-bit (~20GB VRAM for 32B)")
    ap.add_argument("--hourly-rate-usd", type=float, default=1.99)
    args = ap.parse_args()

    from infer.vllm_burst_generate import format_chat_prompt, load_jsonl

    prompts = load_jsonl(Path(args.prompts))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{args.tag}_turn{args.turn}.jsonl"
    out_meta = out_dir / f"{args.tag}_turn{args.turn}_meta.json"

    done_ids = (
        {f"{r['suite']}::{r['task_id']}" for r in load_jsonl(out_jsonl)} if out_jsonl.exists() else set()
    )
    pending = [p for p in prompts if f"{p['suite']}::{p['task_id']}" not in done_ids]
    if not pending and out_meta.exists():
        print(f"[proxy-tuning] SKIP-CACHED {args.tag}", flush=True)
        return

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.large_model, trust_remote_code=True)
    try:
        import flash_attn as _fa  # noqa: F401
        attn_impl = "flash_attention_2" if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else "sdpa"
    except ImportError:
        attn_impl = "sdpa"

    large_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "attn_implementation": attn_impl,
    }
    if args.load_large_in_4bit:
        from transformers import BitsAndBytesConfig

        large_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    large_model = AutoModelForCausalLM.from_pretrained(args.large_model, **large_kwargs).eval()

    small_base = AutoModelForCausalLM.from_pretrained(
        args.small_base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        attn_implementation=attn_impl,
    )
    small_peft = PeftModel.from_pretrained(small_base, args.small_adapter, is_trainable=False).eval()
    load_sec = time.perf_counter() - t0

    t_gen0 = time.perf_counter()
    total_in, total_out = 0, 0
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start : start + args.batch_size]
            max_tok = max(int(c.get("max_new_tokens", 1024)) for c in chunk)
            rendered = [format_chat_prompt(tokenizer, c["system_prompt"], c["user_prompt"]) for c in chunk]
            outs = greedy_generate_proxy_batch(
                large_model, small_peft, tokenizer, rendered, max_new_tokens=max_tok, alpha=args.alpha
            )
            for c, o in zip(chunk, outs):
                total_in += o["input_tokens"]
                total_out += o["output_tokens"]
                rec = {
                    "tag": args.tag,
                    "model_id": args.large_model,
                    "small_base_model": args.small_base_model,
                    "small_adapter": args.small_adapter,
                    "alpha": args.alpha,
                    "turn": args.turn,
                    "suite": c["suite"],
                    "task_id": c["task_id"],
                    "output": o["text"],
                    "candidates": [{"text": o["text"], "output_tokens": o["output_tokens"], "finish_reason": "stop"}],
                    "input_tokens": o["input_tokens"],
                    "output_tokens": o["output_tokens"],
                    "parallel_n": 1,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    gen_sec = time.perf_counter() - t_gen0
    wall_sec = load_sec + gen_sec
    meta = {
        "tag": args.tag,
        "large_model": args.large_model,
        "small_base_model": args.small_base_model,
        "small_adapter": args.small_adapter,
        "alpha": args.alpha,
        "turn": args.turn,
        "n_prompts": len(prompts),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "load_sec": round(load_sec, 2),
        "gen_sec": round(gen_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "agg_output_tok_per_sec": round(total_out / max(gen_sec, 1e-6), 1),
        "est_gpu_usd": round((wall_sec / 3600.0) * args.hourly_rate_usd, 4),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[proxy-tuning] DONE {args.tag}: {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
