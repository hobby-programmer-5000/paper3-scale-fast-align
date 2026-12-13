"""Zero-Idle vLLM Offline Burst Generator for Paper 3 (H100 / H200).

Design principles for minimal RunPod GPU billing:
  1. Offline `vllm.LLM.generate()` continuous batching (no HTTP server overhead, prefix caching ON).
  2. Background async prefetch thread downloads Model i+1 via `hf_transfer` while Model i executes
     on the GPU, and optionally deletes Model i's local cache immediately after completion.
  3. Zero CPU test execution while GPU is billed: dumps raw JSONL outputs + telemetry and exits so
     CPU verification and Turn-2 EGR prompt construction run offline at $0 GPU cost.
  4. Native vLLM LoRA serving (`--adapter-path`) and parallel test-time scaling (`--parallel-n K`
     for S* / CodeMonkeys multi-candidate selection).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

P3_DIR = Path(__file__).resolve().parents[2]
REGISTRY_PATH = P3_DIR / "configs/models_registry.json"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    """Apply tokenizer chat template safely, falling back cleanly if system role is unsupported."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            try:
                return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
    return f"System:\n{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:\n"


def format_chat_token_ids(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    reasoning_effort: str | None = None,
) -> list[int]:
    """Apply tokenizer chat template directly to token IDs (required for exact Qwen4 control tokens)."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    extra: dict[str, Any] = {}
    if reasoning_effort is not None:
        extra["reasoning_effort"] = reasoning_effort
    for candidate_msgs in (msgs, [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]):
        try:
            out = tokenizer.apply_chat_template(
                candidate_msgs,
                tokenize=True,
                add_generation_prompt=True,
                **extra,
            )
            if isinstance(out, dict) or hasattr(out, "input_ids"):
                ids = out["input_ids"] if isinstance(out, dict) else out.input_ids
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                return [int(x) for x in ids]
            if isinstance(out, list):
                if out and isinstance(out[0], list):
                    out = out[0]
                return [int(x) for x in out]
        except Exception:
            if extra:
                extra = {}
                try:
                    out = tokenizer.apply_chat_template(candidate_msgs, tokenize=True, add_generation_prompt=True)
                    if isinstance(out, list):
                        return [int(x) for x in (out[0] if out and isinstance(out[0], list) else out)]
                except Exception:
                    pass
    rendered = format_chat_prompt(tokenizer, system_prompt, user_prompt)
    return [int(x) for x in tokenizer.encode(rendered, add_special_tokens=False)]


def _prefetch_model_weights(model_id: str, cache_dir: str | None) -> None:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            ignore_patterns=["*.msgpack", "*.h5", "original/*"],
        )
    except Exception as exc:
        print(f"[prefetch] non-fatal warning for {model_id}: {exc}", flush=True)


def _cleanup_model_cache(model_id: str, cache_dir: str | None) -> None:
    root = Path(cache_dir) if cache_dir else Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    slug = f"models--{model_id.replace('/', '--')}"
    for cand in (root / slug, root / "hub" / slug):
        if cand.exists():
            shutil.rmtree(cand, ignore_errors=True)
            print(f"[cleanup] removed cached weights: {cand}", flush=True)
    # Also purge unreferenced shared blobs created by vLLM download_dir / hf_hub xet
    for blobs_dir in (root / "blobs", root / "hub" / "blobs"):
        if not blobs_dir.exists():
            continue
        ref: set[Path] = set()
        for p in blobs_dir.parent.rglob("*"):
            if p.is_symlink():
                try:
                    ref.add(p.resolve())
                except Exception:
                    pass
        freed = 0
        for b in blobs_dir.iterdir():
            if b.is_file():
                try:
                    if b.resolve() not in ref:
                        freed += b.stat().st_size
                        b.unlink()
                except Exception:
                    pass
        if freed > 0:
            print(f"[cleanup] purged {freed / (1024**3):.2f} GB unreferenced blobs from {blobs_dir}", flush=True)


def run_single_model_burst(
    *,
    tag: str,
    model_id: str,
    prompts: list[dict[str, Any]],
    out_dir: Path,
    turn: int = 1,
    dtype: str = "bfloat16",
    quantization: str | None = None,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.90,
    tensor_parallel_size: int = 1,
    adapter_path: Path | None = None,
    parallel_n: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    hourly_rate_usd: float = 1.99,
    next_model_id: str | None = None,
    cache_dir: str | None = None,
    cleanup_cache: bool = False,
    language_model_only: bool = False,
    use_token_ids: bool = False,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    import inspect
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    from vllm.lora.request import LoRARequest
    try:
        from vllm.inputs import TokensPrompt
    except ImportError:
        TokensPrompt = None  # type: ignore[assignment]

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"turn{turn}" if parallel_n == 1 else f"turn{turn}_n{parallel_n}"
    out_jsonl = out_dir / f"{tag}_{suffix}.jsonl"
    out_meta = out_dir / f"{tag}_{suffix}_meta.json"

    done_ids: set[str] = set()
    if out_jsonl.exists():
        for row in load_jsonl(out_jsonl):
            done_ids.add(f"{row['suite']}::{row['task_id']}")
    pending = [p for p in prompts if f"{p['suite']}::{p['task_id']}" not in done_ids]

    if not pending and out_meta.exists():
        print(f"[vllm-burst] SKIP-CACHED {tag} ({len(done_ids)}/{len(prompts)})", flush=True)
        return json.loads(out_meta.read_text(encoding="utf-8"))

    # Start background prefetch of next model ONLY if >95 GB free on cache disk (prevents ENOSPC!)
    prefetch_thread: threading.Thread | None = None
    if next_model_id:
        check_path = Path(cache_dir) if cache_dir else Path("/tmp")
        check_path.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(check_path).free / (1024**3)
        if free_gb >= 95.0:
            prefetch_thread = threading.Thread(
                target=_prefetch_model_weights, args=(next_model_id, cache_dir), daemon=True
            )
            prefetch_thread.start()
        else:
            print(f"[prefetch] skipping async prefetch ({free_gb:.1f} GB free < 95 GB safety threshold)", flush=True)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, cache_dir=cache_dir)

    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": dtype,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": tensor_parallel_size,
        "enable_prefix_caching": True,
        "trust_remote_code": True,
    }
    if quantization:
        llm_kwargs["quantization"] = quantization
    if cache_dir:
        llm_kwargs["download_dir"] = cache_dir
    if adapter_path is not None:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
    if language_model_only:
        engine_fields = getattr(EngineArgs, "__dataclass_fields__", {}) or inspect.signature(EngineArgs.__init__).parameters
        if "language_model_only" in engine_fields:
            llm_kwargs["language_model_only"] = True
        else:
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

    llm = LLM(**llm_kwargs)
    load_sec = time.perf_counter() - t_load0

    lora_req = (
        LoRARequest(lora_name=tag, lora_int_id=1, lora_path=str(adapter_path))
        if adapter_path is not None
        else None
    )

    # Group pending prompts by max_new_tokens so vLLM saturates GPU in minimal mega-batches
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in pending:
        buckets[int(item.get("max_new_tokens", 1024))].append(item)

    total_in_tok = 0
    total_out_tok = 0
    t_gen0 = time.perf_counter()

    auto_tok_ids = use_token_ids or ("qwen4" in model_id.lower()) or ("cyber-frost-35b" in model_id.lower())
    with out_jsonl.open("a", encoding="utf-8") as fout:
        for max_tok, items in sorted(buckets.items()):
            if auto_tok_ids and TokensPrompt is not None:
                vllm_inputs: Any = [
                    TokensPrompt(
                        prompt_token_ids=format_chat_token_ids(
                            tokenizer, it["system_prompt"], it["user_prompt"], reasoning_effort=reasoning_effort
                        )
                    )
                    for it in items
                ]
            else:
                vllm_inputs = [
                    format_chat_prompt(tokenizer, it["system_prompt"], it["user_prompt"])
                    for it in items
                ]
            eff_temp = temperature if parallel_n == 1 else (temperature if temperature > 0 else 0.6)
            sp = SamplingParams(
                n=parallel_n,
                temperature=eff_temp,
                top_p=top_p if eff_temp > 0 else 1.0,
                max_tokens=max_tok,
            )
            outputs = llm.generate(vllm_inputs, sp, lora_request=lora_req, use_tqdm=True)
            for it, req_out in zip(items, outputs):
                in_tok = len(req_out.prompt_token_ids)
                candidates = [
                    {
                        "text": o.text,
                        "output_tokens": len(o.token_ids),
                        "finish_reason": o.finish_reason,
                    }
                    for o in req_out.outputs
                ]
                out_tok_sum = sum(c["output_tokens"] for c in candidates)
                total_in_tok += in_tok
                total_out_tok += out_tok_sum
                rec = {
                    "tag": tag,
                    "model_id": model_id,
                    "adapter_path": str(adapter_path) if adapter_path else "",
                    "turn": turn,
                    "suite": it["suite"],
                    "task_id": it["task_id"],
                    "output": candidates[0]["text"] if candidates else "",
                    "candidates": candidates,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok_sum,
                    "parallel_n": parallel_n,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    gen_sec = time.perf_counter() - t_gen0
    wall_sec = load_sec + gen_sec
    tok_per_sec = total_out_tok / max(gen_sec, 1e-6)
    est_usd = (wall_sec / 3600.0) * hourly_rate_usd

    meta = {
        "tag": tag,
        "model_id": model_id,
        "adapter_path": str(adapter_path) if adapter_path else "",
        "turn": turn,
        "parallel_n": parallel_n,
        "n_prompts_total": len(prompts),
        "n_prompts_generated_this_run": len(pending),
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "load_sec": round(load_sec, 2),
        "gen_sec": round(gen_sec, 2),
        "wall_sec": round(wall_sec, 2),
        "agg_output_tok_per_sec": round(tok_per_sec, 1),
        "hourly_rate_usd": hourly_rate_usd,
        "est_gpu_usd": round(est_usd, 4),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[vllm-burst] DONE {tag}: {json.dumps(meta)}", flush=True)

    # Release VRAM cleanly before next model
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if cleanup_cache:
        _cleanup_model_cache(model_id, cache_dir)
    if prefetch_thread is not None:
        prefetch_thread.join(timeout=600)

    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Idle vLLM Offline Burst Generator")
    ap.add_argument("--tier", type=str, default="", help="Registry tier (tier_h100_14b_35b | tier_h200_80b_125b)")
    ap.add_argument("--tags", type=str, default="", help="Comma-separated subset of model tags to run")
    ap.add_argument("--model-id", type=str, default="", help="Explicit HF model ID (overrides registry)")
    ap.add_argument("--tag", type=str, default="", help="Explicit run tag when using --model-id")
    ap.add_argument("--adapter-path", type=str, default="", help="Optional PEFT LoRA adapter directory")
    ap.add_argument("--prompts", type=str, required=True, help="Input prompts JSONL")
    ap.add_argument("--out-dir", type=str, default=str(P3_DIR / "results/raw"))
    ap.add_argument("--turn", type=int, default=1)
    ap.add_argument("--parallel-n", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    ap.add_argument("--hourly-rate-usd", type=float, default=1.99)
    ap.add_argument("--max-budget-usd", type=float, default=10.0, help="Hard USD cap for this burst invocation")
    ap.add_argument("--cache-dir", type=str, default=os.environ.get("HF_HOME", ""))
    ap.add_argument("--cleanup-cache", action="store_true")
    ap.add_argument("--no-prefetch", action="store_true", help="Disable async prefetch (for >100GB models)")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument("--max-model-len", type=int, default=24576)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument("--use-token-ids", action="store_true")
    ap.add_argument("--reasoning-effort", type=str, default="", help="Optional Qwen4 reasoning_effort (xhigh|high|low|off)")
    args = ap.parse_args()

    prompts = load_jsonl(Path(args.prompts))
    out_dir = Path(args.out_dir)
    cache_dir = args.cache_dir or None

    queue: list[dict[str, Any]] = []
    if args.model_id:
        queue.append(
            {
                "tag": args.tag or args.model_id.split("/")[-1],
                "model_id": args.model_id,
                "dtype": args.dtype,
                "quantization": None,
                "max_model_len": args.max_model_len,
                "gpu_memory_utilization": 0.90,
                "language_model_only": args.language_model_only,
                "use_token_ids": args.use_token_ids,
                "reasoning_effort": args.reasoning_effort or None,
            }
        )
    else:
        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        entries = list(reg.get(args.tier, []))
        if args.tags:
            allow = {t.strip() for t in args.tags.split(",") if t.strip()}
            entries = [e for e in entries if e["tag"] in allow]
        queue = entries

    if not queue:
        raise SystemExit("No models matched --tier/--tags or --model-id.")

    ledger: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    t_batch0 = time.perf_counter()
    for idx, entry in enumerate(queue):
        spent_usd = ((time.perf_counter() - t_batch0) / 3600.0) * args.hourly_rate_usd
        if spent_usd >= args.max_budget_usd:
            print(
                f"[vllm-burst] HARD BUDGET CAP REACHED (${spent_usd:.3f} >= ${args.max_budget_usd:.2f}). Stopping cleanly.",
                flush=True,
            )
            break
        nxt = None if args.no_prefetch else (queue[idx + 1]["model_id"] if idx + 1 < len(queue) else None)
        try:
            meta = run_single_model_burst(
                tag=entry["tag"],
                model_id=entry["model_id"],
                prompts=prompts,
                out_dir=out_dir,
                turn=args.turn,
                dtype=entry.get("dtype", "bfloat16"),
                quantization=entry.get("quantization"),
                max_model_len=int(entry.get("max_model_len", 16384)),
                gpu_memory_utilization=float(entry.get("gpu_memory_utilization", 0.90)),
                tensor_parallel_size=args.tp,
                adapter_path=Path(args.adapter_path) if args.adapter_path else None,
                parallel_n=args.parallel_n,
                temperature=args.temperature,
                hourly_rate_usd=args.hourly_rate_usd,
                next_model_id=nxt,
                cache_dir=cache_dir,
                cleanup_cache=args.cleanup_cache,
                language_model_only=bool(entry.get("language_model_only", False)),
                use_token_ids=bool(entry.get("use_token_ids", False)),
                reasoning_effort=entry.get("reasoning_effort"),
            )
            ledger.append(meta)
        except Exception as exc:
            err_rec = {"tag": entry["tag"], "model_id": entry["model_id"], "error": str(exc)}
            errors.append(err_rec)
            err_path = out_dir / f"{entry['tag']}_turn{args.turn}_ERROR.json"
            err_path.write_text(json.dumps(err_rec, indent=2), encoding="utf-8")
            print(f"[vllm-burst] ERROR on {entry['tag']} (continuing to next model): {exc}", flush=True)
            if args.cleanup_cache:
                _cleanup_model_cache(entry["model_id"], cache_dir)

    total_sec = time.perf_counter() - t_batch0
    total_usd = (total_sec / 3600.0) * args.hourly_rate_usd
    print(
        f"[vllm-burst] ALL DONE ({len(ledger)} ok, {len(errors)} err) | "
        f"total_min={total_sec/60:.2f} | est_usd=${total_usd:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
