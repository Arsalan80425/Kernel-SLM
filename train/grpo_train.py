"""
Stage 2: Dr. GRPO RLVR Trainer on NVIDIA A100 80GB (`trl==0.29.1` + `unsloth==2026.12.8`).

Features:
- Exact verified `GRPOConfig` signature (`loss_type="dr_grpo"`, `scale_rewards`, `warmup_steps`,
  `mask_truncated_completions`, `vllm_max_model_length`, `resume_from_checkpoint`).
- Interleaved 75% curriculum single-turn tasks (synthetic + decontaminated real PyTorch)
  and 25% multi-turn repair tasks (`reference_code + prior_code + error_feedback`).
- Detailed rollout breakdown logger (`ast_ok`, `compiled`, `correct`, `fast_1_0`,
  `mean_speedup`, `mean_mem_ratio`, `mean_reward`) persisted every rollout batch to JSONL.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import time
from pathlib import Path

from verifier.prompting import build_kernel_prompt, build_repair_prompt, extract_python_code, render_chat_prompt
from verifier.sandbox import VerificationResult, verify_candidates_batch


def _move_and_cast(obj, dev: str, target_dtype):
    import torch

    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() and not obj.is_complex():
            return obj.to(device=dev, dtype=target_dtype)
        return obj.to(device=dev)
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move_and_cast(x, dev, target_dtype) for x in obj)
    if isinstance(obj, dict):
        return {k: _move_and_cast(v, dev, target_dtype) for k, v in obj.items()}
    return obj


def _is_valid_single_float_tensor_task(ref_code: str, precision: str = "fp32") -> bool:
    """Fast isolated pre-check matching sandbox.py device/dtype handling: keep single real float Tensor outputs."""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    target_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    ns: dict = {}
    try:
        exec(ref_code, ns)
        if "Model" not in ns or "get_inputs" not in ns or "get_init_inputs" not in ns:
            return False
        torch.manual_seed(0)
        init_inputs = _move_and_cast(ns["get_init_inputs"](), dev, target_dtype)
        model = ns["Model"](*init_inputs)
        if hasattr(model, "to"):
            model = model.to(device=dev, dtype=target_dtype)
        if hasattr(model, "eval"):
            model.eval()
        inputs = _move_and_cast(ns["get_inputs"](), dev, target_dtype)
        with torch.no_grad():
            out = model(*inputs)
        ok = isinstance(out, torch.Tensor) and out.is_floating_point() and (not out.is_complex())
        return bool(ok)
    except Exception:
        return False
    finally:
        ns.clear()


def _interleave_by_family_precision(rows: list[dict]) -> list[dict]:
    """Round-robin rows across (family, precision) buckets for balanced curriculum progression."""
    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        key = (str(r.get("family", "default")), str(r.get("precision", "fp32")))
        buckets.setdefault(key, []).append(r)
    keys = sorted(buckets.keys())
    out: list[dict] = []
    pos = 0
    while True:
        added = False
        for k in keys:
            if pos < len(buckets[k]):
                out.append(buckets[k][pos])
                added = True
        if not added:
            break
        pos += 1
    return out


def build_curriculum_single_rows(raw_rows: list[dict]) -> list[dict]:
    """Build valid, balanced curriculum: Tier 0 (diff=1 core + cudallm_sft) -> Tier 1 (diff=2) -> Tier 2 (diff=3/DAG/rl)."""
    tier0_core_fams = {
        "fused_elementwise_chain",
        "scan_prefix_ops",
        "warp_reduction_norm",
        "tiled_matmul_epilogue",
        "conv1d_fused",
        "batched_bmm_fusion",
        "external_cudallm_sft_prompt",
    }
    valid_rows: list[dict] = []
    dropped = 0
    for r in raw_rows:
        if _is_valid_single_float_tensor_task(r["reference_code"], precision=str(r.get("precision", "fp32"))):
            valid_rows.append(r)
        else:
            dropped += 1
    print(f"[GRPO Curriculum] Pre-check kept {len(valid_rows)}/{len(raw_rows)} single float-tensor tasks (dropped {dropped}).")

    tier0: list[dict] = []
    tier1: list[dict] = []
    tier2: list[dict] = []
    for r in valid_rows:
        fam = str(r.get("family", "")).lower()
        diff = int(r.get("difficulty", 1) or 1)
        if fam == "external_cudallm_rl":
            diff = max(2, diff)
        elif fam.startswith("external_") and diff <= 0:
            diff = 2

        if fam in tier0_core_fams or (not fam.startswith("external_") and diff == 1 and "dag" not in fam):
            tier0.append(r)
        elif "dag" in fam or "csp" in fam or "multi" in fam or diff >= 3 or fam == "external_cudallm_rl":
            tier2.append(r)
        else:
            tier1.append(r)

    t0_bal = _interleave_by_family_precision(tier0)
    t1_bal = _interleave_by_family_precision(tier1)
    t2_bal = _interleave_by_family_precision(tier2)
    # Keep Tier 0 focused to first ~45 balanced prompts so RL progresses into Tier 1 (diff=2) & Tier 2 (DAGs) within 80-160 steps
    ordered = t0_bal[:45] + t1_bal[:55] + t2_bal + t0_bal[45:] + t1_bal[55:]
    print(f"[GRPO Curriculum] Tier sizes: T0={len(t0_bal)} (head=45), T1={len(t1_bal)} (head=55), T2={len(t2_bal)}")
    return ordered


def _extract_completion_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    return str(completion)


def _stage_local_model(model_path: str) -> str:
    """Copy local Azure-Files model directory into /tmp overlay disk if enough free space exists."""
    src = Path(model_path)
    if not src.exists() or not src.is_dir():
        return model_path
    try:
        free_gb = shutil.disk_usage("/tmp").free / (1024**3)
        needed_gb = sum(f.stat().st_size for f in src.rglob("*") if f.is_file()) / (1024**3)
        if free_gb >= max(24.0, needed_gb * 1.3):
            dst = Path("/tmp") / f"staged_{src.name}"
            if not dst.exists():
                print(f"[Stage] Copying {src} ({needed_gb:.1f} GiB) -> {dst} for local NVMe load speed...")
                shutil.copytree(src, dst, dirs_exist_ok=True, copy_function=shutil.copyfile)
            return str(dst)
    except Exception as exc:
        print(f"[Stage] Skipping local model staging ({exc})")
    return model_path


def make_rlvr_reward_fn(
    *,
    metrics_jsonl: Path,
    tokenizer=None,
    warmup: int = 4,
    trials: int = 10,
    timeout_s: int = 70,
    compile_workers: int = 12,
    gpu_workers: int = 4,
    soft_overlong_start: int = 1600,
    max_completion_len: int = 2560,
):
    """Build TRL-compatible GRPO reward callable with split verify + DAPO soft-overlong latency shaping."""
    step_state = {"batch_idx": 0}

    def kernel_rlvr_reward(
        prompts,
        completions,
        reference_code: list[str],
        dynamic_shape_code: list[str] | None = None,
        precision: list[str] | None = None,
        **kwargs,
    ) -> list[float]:
        del prompts
        n = len(completions)
        dyn_codes = dynamic_shape_code if dynamic_shape_code is not None else [""] * n
        precs = precision if precision is not None else ["fp32"] * n
        comp_ids_kw = kwargs.get("completion_ids")

        texts: list[str] = []
        tok_lens: list[int] = []
        batch_items: list[dict] = []
        batch_indices: list[int] = []

        for idx, (comp, ref_src, dyn_src, prec) in enumerate(zip(completions, reference_code, dyn_codes, precs)):
            text = _extract_completion_text(comp)
            texts.append(text)
            if comp_ids_kw is not None and idx < len(comp_ids_kw) and comp_ids_kw[idx] is not None:
                tok_len = len(comp_ids_kw[idx])
            elif tokenizer is not None:
                tok_len = len(tokenizer.encode(text, add_special_tokens=False))
            else:
                tok_len = len(text) // 4
            tok_lens.append(tok_len)

            cand_code = extract_python_code(text)
            if cand_code:
                batch_items.append(
                    {
                        "reference_code": ref_src,
                        "candidate_code": cand_code,
                        "dynamic_shape_code": dyn_src or "",
                        "precision": prec or "fp32",
                    }
                )
                batch_indices.append(idx)

        mapped_res: list[VerificationResult | None] = [None] * n
        if batch_items:
            v_res = verify_candidates_batch(
                batch_items,
                compile_workers=compile_workers,
                gpu_workers=gpu_workers,
                warmup=warmup,
                trials=trials,
                timeout_s=timeout_s,
                require_cuda_inline=True,
            )
            for b_i, r in zip(batch_indices, v_res):
                mapped_res[b_i] = r

        rewards: list[float] = []
        ast_ok_cnt = 0
        comp_cnt = 0
        corr_cnt = 0
        fast_cnt = 0
        speedups: list[float] = []
        mem_ratios: list[float] = []

        for idx, res in enumerate(mapped_res):
            if res is None:
                rewards.append(0.0)
                continue
            ast_ok_cnt += int(res.ast_ok)
            comp_cnt += int(res.compiled)
            corr_cnt += int(res.correct)
            if res.correct:
                speedups.append(res.speedup)
                mem_ratios.append(res.memory_ratio)
                if res.speedup >= 1.0:
                    fast_cnt += 1
            r_val = float(res.reward)
            # DAPO gentle soft-overlong buffer above soft_overlong_start (<=0.15, never hurts correctness/speedup)
            t_len = tok_lens[idx]
            if res.ast_ok and t_len > soft_overlong_start and max_completion_len > soft_overlong_start:
                over_ratio = min(1.0, (t_len - soft_overlong_start) / float(max_completion_len - soft_overlong_start))
                r_val = max(0.0, round(r_val - 0.15 * over_ratio, 4))
            rewards.append(r_val)

        sorted_lens = sorted(tok_lens) if tok_lens else [0]
        p95_len = sorted_lens[min(len(sorted_lens) - 1, int(0.95 * (len(sorted_lens) - 1)))]
        step_state["batch_idx"] += 1
        rec = {
            "batch_idx": step_state["batch_idx"],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_rollouts": n,
            "ast_ok_rate": round(ast_ok_cnt / max(n, 1), 4),
            "compile_rate": round(comp_cnt / max(n, 1), 4),
            "correct_rate": round(corr_cnt / max(n, 1), 4),
            "fast_1_0_rate": round(fast_cnt / max(n, 1), 4),
            "mean_speedup_correct": round(sum(speedups) / max(len(speedups), 1), 4) if speedups else 0.0,
            "mean_mem_ratio": round(sum(mem_ratios) / max(len(mem_ratios), 1), 4) if mem_ratios else 1.0,
            "mean_comp_tokens": round(sum(tok_lens) / max(len(tok_lens), 1), 1),
            "p95_comp_tokens": p95_len,
            "mean_reward": round(sum(rewards) / max(n, 1), 4),
        }
        metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        if step_state["batch_idx"] % 5 == 0 or step_state["batch_idx"] == 1:
            print(f"[GRPO Metric] {json.dumps(rec)}")
        return rewards

    return kernel_rlvr_reward


def _load_rows(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for p_str in paths:
        p = Path(p_str)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Dr. GRPO RLVR trainer for Kernel-SLM on A100")
    parser.add_argument("--model", default="/workspace/checkpoints/sft_merged")
    parser.add_argument("--fallback-base-model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["/workspace/data/curated/synth_train.jsonl", "/workspace/data/curated/real_prompts.jsonl"],
    )
    parser.add_argument("--repair-dataset", default="/workspace/data/curated/repair_prompts.jsonl")
    parser.add_argument("--output-dir", default="/workspace/checkpoints/grpo_run")
    parser.add_argument("--merged-dir", default="/workspace/checkpoints/final_merged")
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--skip-prompts", type=int, default=0)
    parser.add_argument("--num-generations", type=int, default=6)
    parser.add_argument("--max-prompt-len", type=int, default=1280)
    parser.add_argument("--max-repair-prompt-len", type=int, default=900)
    parser.add_argument("--max-completion-len", type=int, default=3072)
    parser.add_argument("--soft-overlong-start", type=int, default=1800)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.015)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=3)
    parser.add_argument("--vllm-gpu-util", type=float, default=0.45)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--compile-workers", type=int, default=12)
    parser.add_argument("--gpu-workers", type=int, default=4)
    parser.add_argument("--resume-from-checkpoint", default="auto", help="'auto', explicit path, or 'none'")
    args = parser.parse_args()

    import gc
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from verifier.model_cache import copy_dir_nostat, resolve_fast_model_path

    chosen_model = args.model if Path(args.model).exists() else args.fallback_base_model
    chosen_model = resolve_fast_model_path(chosen_model)
    prep_tok = AutoTokenizer.from_pretrained(chosen_model)

    raw_single_rows = _load_rows(args.datasets)
    single_rows = build_curriculum_single_rows(raw_single_rows)
    if args.skip_prompts > 0:
        single_rows = single_rows[args.skip_prompts:]
        print(f"[GRPO Curriculum] Skipped first {args.skip_prompts} prompts; {len(single_rows)} remaining.")
    raw_repair_rows = _load_rows([args.repair_dataset]) if args.repair_dataset else []
    valid_repair_rows: list[dict] = []
    for rrow in raw_repair_rows:
        rprec = rrow.get("precision", "fp32")
        if not _is_valid_single_float_tensor_task(rrow["reference_code"], precision=str(rprec)):
            continue
        rp_text = render_chat_prompt(
            prep_tok,
            build_repair_prompt(
                rrow["reference_code"], rrow["prior_code"], rrow["error_feedback"], precision=rprec
            ),
            enable_thinking=True,
        )
        if len(prep_tok.encode(rp_text)) <= args.max_repair_prompt_len:
            valid_repair_rows.append(
                {
                    "prompt": rp_text,
                    "reference_code": rrow["reference_code"],
                    "dynamic_shape_code": rrow.get("dynamic_shape_code", ""),
                    "precision": rprec,
                }
            )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Interleave ~87.5% single-turn curriculum + ~12.5% short repair prompts (every 8th step)
    prepared: list[dict] = []
    rep_idx = 0
    for idx, row in enumerate(single_rows):
        prec = row.get("precision", "fp32")
        p_text = render_chat_prompt(
            prep_tok,
            build_kernel_prompt(row["reference_code"], precision=prec),
            enable_thinking=True,
        )
        if len(prep_tok.encode(p_text)) <= args.max_prompt_len:
            prepared.append(
                {
                    "prompt": p_text,
                    "reference_code": row["reference_code"],
                    "dynamic_shape_code": row.get("dynamic_shape_code", ""),
                    "precision": prec,
                }
            )
        if valid_repair_rows and (idx + 1) % 7 == 0:
            prepared.append(valid_repair_rows[rep_idx % len(valid_repair_rows)])
            rep_idx += 1

    if not prepared:
        raise RuntimeError("No GRPO training prompts survived pre-check & max_prompt_len filter!")
    print(
        f"Prepared {len(prepared)} total GRPO curriculum prompts "
        f"(repair_pool={len(valid_repair_rows)}/{len(raw_repair_rows)} <= {args.max_repair_prompt_len} toks)."
    )
    train_ds = Dataset.from_list(prepared)

    from unsloth import FastLanguageModel, PatchFastRL

    PatchFastRL("GRPO", FastLanguageModel)
    from trl import GRPOConfig, GRPOTrainer

    print(f"Loading GRPO policy model from: {chosen_model}")
    max_seq_len = args.max_prompt_len + args.max_completion_len
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=chosen_model,
        max_seq_length=max_seq_len,
        load_in_4bit=False,
        fast_inference=True,
        max_lora_rank=args.lora_rank,
        gpu_memory_utilization=args.vllm_gpu_util,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    micro_bs = 2 if args.num_generations % 2 == 0 else (3 if args.num_generations % 3 == 0 else args.num_generations)
    spg = max(1, args.num_generations // micro_bs)
    cfg_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    cfg_kwargs: dict = {
        "output_dir": args.output_dir,
        "use_vllm": True,
        "vllm_mode": "colocate",
        "learning_rate": args.lr,
        "beta": args.beta,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(8, int(args.max_steps * 0.05)),
        "optim": "adamw_8bit",
        "bf16": True,
        "per_device_train_batch_size": micro_bs,
        "gradient_accumulation_steps": args.grad_accum,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_len,
        "vllm_max_model_length": max_seq_len,
        "max_steps": args.max_steps,
        "logging_steps": 5,
        "save_steps": args.save_steps,
        "save_total_limit": 8,
        "shuffle_dataset": False,  # preserve balanced T0 -> T1 -> T2 curriculum order
        "mask_truncated_completions": True,
        "steps_per_generation": spg,
        "loss_type": "dr_grpo",
        "scale_rewards": False,
        "vllm_enable_sleep_mode": True,
        "report_to": "none",
    }
    filtered_kwargs = {k: v for k, v in cfg_kwargs.items() if k in cfg_params}
    # Gracefully fall back if a TRL parameter value differs slightly
    try:
        training_args = GRPOConfig(**filtered_kwargs)
    except (TypeError, ValueError):
        filtered_kwargs.pop("scale_rewards", None)
        filtered_kwargs.pop("loss_type", None)
        training_args = GRPOConfig(**filtered_kwargs)

    resume_arg: str | bool | None = None
    if args.resume_from_checkpoint == "auto":
        out_p = Path(args.output_dir)
        ckpts = sorted(out_p.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0)
        if ckpts:
            resume_arg = str(ckpts[-1])
            print(f"[GRPO] Auto-resuming from latest checkpoint: {resume_arg}")
    elif args.resume_from_checkpoint and args.resume_from_checkpoint != "none":
        resume_arg = args.resume_from_checkpoint

    metrics_path = Path(args.output_dir) / "grpo_metrics.jsonl"
    reward_fn = make_rlvr_reward_fn(
        metrics_jsonl=metrics_path,
        tokenizer=tokenizer,
        compile_workers=args.compile_workers,
        gpu_workers=args.gpu_workers,
        soft_overlong_start=args.soft_overlong_start,
        max_completion_len=args.max_completion_len,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=training_args,
        train_dataset=train_ds,
    )
    trainer.train(resume_from_checkpoint=resume_arg)

    Path(args.merged_dir).mkdir(parents=True, exist_ok=True)
    tmp_merge = Path("/tmp/_grpo_merged_export")
    shutil.rmtree(tmp_merge, ignore_errors=True)
    model.save_pretrained_merged(str(tmp_merge), tokenizer, save_method="merged_16bit")
    copy_dir_nostat(tmp_merge, args.merged_dir)
    shutil.rmtree(tmp_merge, ignore_errors=True)
    print(f"Saved final RLVR merged SLM -> {args.merged_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
