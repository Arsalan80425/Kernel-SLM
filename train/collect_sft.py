"""
Stage 1a: Collect verified out-of-distribution & decontaminated CUDA/Triton SFT trajectories
via Profiling Rejection Sampling + Multi-Turn Compiler/D1-D4/Profiler Repair.

Outputs two curated trajectory types:
  1. Single-turn fast verified pairs (`speedup >= 0.95`, keeping <think> reasoning).
  2. Multi-turn repair trajectories (Turn 1 failed or slow < 0.90x -> Profiler/Error
     Feedback -> Turn 2 passing & fast >= 0.95x).
Also exports unresolved `(reference_code, prior_code, feedback)` states into a separate
`repair_prompts.jsonl` pool used during Stage 2 GRPO RLVR.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path

from verifier.prompting import (
    build_kernel_prompt,
    build_repair_prompt,
    condense_thinking_trace,
    extract_python_code,
    render_chat_prompt,
)
from verifier.sandbox import verify_candidates_batch


def load_jsonl_multi(paths: list[Path], max_tasks: int | None = None) -> list[dict]:
    """Load stratified tasks evenly across datasets and operator families."""
    per_source: list[list[dict]] = []
    for p in paths:
        if not p.exists():
            continue
        bucket: dict[str, list[dict]] = {}
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    fam = str(row.get("family", "default"))
                    bucket.setdefault(fam, []).append(row)
        # Round-robin across families inside this source so every op family gets equal coverage
        interleaved: list[dict] = []
        keys = sorted(bucket.keys())
        pos = 0
        while len(interleaved) < sum(len(v) for v in bucket.values()):
            added = False
            for k in keys:
                if pos < len(bucket[k]):
                    interleaved.append(bucket[k][pos])
                    added = True
            if not added:
                break
            pos += 1
        if interleaved:
            per_source.append(interleaved)

    if not per_source:
        return []

    rows: list[dict] = []
    pos = 0
    while True:
        added = False
        for src_rows in per_source:
            if pos < len(src_rows):
                rows.append(src_rows[pos])
                added = True
                if max_tasks is not None and len(rows) >= max_tasks:
                    return rows
        if not added:
            break
        pos += 1
    return rows


def _format_feedback(res) -> str:
    if not res.ast_ok:
        return f"AST anti-hack policy rejected candidate: {res.error}"
    if not res.compiled:
        return f"CUDA/Triton compilation failed:\n{res.error}"
    if not res.correct:
        return f"Compiled successfully, but FAILED correctness (D1-D4 / dynamic shape):\n{res.error}"
    return (
        f"Compiled and passed correctness, but runtime is slow: speedup={res.speedup:.2f}x "
        f"(candidate={res.candidate_ms:.4f}ms vs baseline={res.baseline_ms:.4f}ms, memory_ratio={res.memory_ratio:.2f}). "
        f"Fuse passes, vectorize global loads/stores, or use Tensor Cores / shared memory tiling to exceed 1.15x."
    )


def _condense_assistant_text(raw_text: str, max_think_chars: int = 1600) -> str:
    txt = (raw_text or "").strip()
    m = re.search(r"<think>(.*?)</think>(.*)", txt, flags=re.DOTALL)
    if m:
        inner = condense_thinking_trace(m.group(1), max_chars=max_think_chars)
        rest = m.group(2).strip()
        return f"<think>\n{inner}\n</think>\n\n{rest}"
    if "<think>" not in txt:
        return f"<think>\n\n</think>\n\n{txt}"
    return txt


def _load_seen_task_ids(path: Path) -> set[str]:
    seen: set[str] = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                tid = str(row.get("task_id", ""))
                if tid.endswith("_repair"):
                    tid = tid[:-7]
                if tid:
                    seen.add(tid)
            except Exception:
                continue
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect verified SFT & multi-turn repair trajectories via vLLM")
    parser.add_argument("--model", required=True)
    parser.add_argument("--datasets", nargs="+", default=["/workspace/data/curated/synth_train.jsonl"])
    parser.add_argument("--output", default="/workspace/data/curated/sft_self_distilled.jsonl")
    parser.add_argument("--repair-bank-out", default="/workspace/data/curated/repair_prompts.jsonl")
    parser.add_argument("--max-tasks", type=int, default=600)
    parser.add_argument("--samples-per-task", type=int, default=4)
    parser.add_argument("--repair-rounds", type=int, default=1)
    parser.add_argument("--fast-threshold", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2560)
    parser.add_argument("--thinking-mode", choices=["on", "mix", "off"], default="on")
    parser.add_argument("--compile-workers", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from verifier.model_cache import resolve_fast_model_path

    tasks = load_jsonl_multi([Path(p) for p in args.datasets], max_tasks=args.max_tasks)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    repair_bank_path = Path(args.repair_bank_out)
    repair_bank_path.parent.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    if args.resume:
        seen_ids = _load_seen_task_ids(out_path) | _load_seen_task_ids(repair_bank_path)
        before_cnt = len(tasks)
        tasks = [r for r in tasks if str(r.get("task_id", "")) not in seen_ids]
        print(f"[SFT Collect --resume] Skipping {before_cnt - len(tasks)} seen tasks; {len(tasks)} remaining.")
        if not tasks:
            return 0

    fast_model = resolve_fast_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(fast_model)
    llm = LLM(
        model=fast_model,
        dtype="bfloat16",
        gpu_memory_utilization=0.78,
        max_model_len=8192,
    )

    if args.thinking_mode == "on":
        n_think, n_fast = args.samples_per_task, 0
    elif args.thinking_mode == "off":
        n_think, n_fast = 0, args.samples_per_task
    else:
        n_think = max(1, args.samples_per_task // 2)
        n_fast = max(0, args.samples_per_task - n_think)

    outputs_think = None
    if n_think > 0:
        sampling_think = SamplingParams(
            n=n_think,
            temperature=args.temperature,
            top_p=0.95,
            max_tokens=args.max_tokens,
        )
        prompts_think = [
            render_chat_prompt(
                tokenizer,
                build_kernel_prompt(row["reference_code"], precision=row.get("precision", "fp32")),
                enable_thinking=True,
            )
            for row in tasks
        ]
        print(f"[SFT Collect] Generating {len(tasks)} x {n_think} thinking rollouts (max_tokens={args.max_tokens})...")
        outputs_think = llm.generate(prompts_think, sampling_think)

    outputs_fast = None
    if n_fast > 0:
        sampling_fast = SamplingParams(
            n=n_fast,
            temperature=max(0.4, args.temperature - 0.15),
            top_p=0.95,
            max_tokens=args.max_tokens,
        )
        prompts_fast = [
            render_chat_prompt(
                tokenizer,
                build_kernel_prompt(row["reference_code"], precision=row.get("precision", "fp32")),
                enable_thinking=False,
            )
            for row in tasks
        ]
        print(f"[SFT Collect] Generating {len(tasks)} x {n_fast} direct rollouts (max_tokens={args.max_tokens})...")
        outputs_fast = llm.generate(prompts_fast, sampling_fast)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    batch_items: list[dict] = []
    batch_meta: list[tuple[int, str, str]] = []
    for idx, row in enumerate(tasks):
        prec = row.get("precision", "fp32")
        dyn_src = row.get("dynamic_shape_code", "")
        merged_cands: list[str] = []
        if outputs_think is not None:
            merged_cands.extend(c.text for c in outputs_think[idx].outputs)
        if outputs_fast is not None:
            merged_cands.extend(c.text for c in outputs_fast[idx].outputs)
        for cand_text in merged_cands:
            code = extract_python_code(cand_text)
            if not code:
                continue
            batch_items.append(
                {
                    "reference_code": row["reference_code"],
                    "candidate_code": code,
                    "dynamic_shape_code": dyn_src,
                    "precision": prec,
                }
            )
            batch_meta.append((idx, cand_text, code))

    print(
        f"[SFT Collect] Batch-verifying {len(batch_items)} Turn-1 candidates "
        f"(compile_workers={args.compile_workers}, gpu_workers={args.workers})..."
    )
    batch_res = verify_candidates_batch(
        batch_items,
        compile_workers=args.compile_workers,
        gpu_workers=args.workers,
        warmup=4,
        trials=12,
        timeout_s=85,
        require_cuda_inline=True,
    )

    per_task_best: dict[int, tuple[str, object]] = {}
    per_task_slow: dict[int, tuple[str, object]] = {}
    for (idx, cand_text, code), res in zip(batch_meta, batch_res):
        fam = str(tasks[idx].get("family", "")).lower()
        thresh = 0.80 if ("dag" in fam or "chain" in fam) else args.fast_threshold
        if res.correct and res.speedup >= thresh:
            prev = per_task_best.get(idx)
            if prev is None or res.speedup > prev[1].speedup:
                per_task_best[idx] = (_condense_assistant_text(cand_text), res)
        else:
            prev_s = per_task_slow.get(idx)
            if (
                prev_s is None
                or (res.compiled and not prev_s[1].compiled)
                or (res.correct and (not prev_s[1].correct or res.speedup > prev_s[1].speedup))
            ):
                per_task_slow[idx] = (code, res)

    single_accepted = 0
    repair_accepted = 0
    repair_bank_count = 0
    pending_repairs: list[tuple[dict, str, object]] = []

    out_mode = "a" if (args.resume and out_path.exists()) else "w"
    rb_mode = "a" if (args.resume and repair_bank_path.exists()) else "w"
    with out_path.open(out_mode, encoding="utf-8") as out_fh, repair_bank_path.open(rb_mode, encoding="utf-8") as rb_fh:
        for idx, row in enumerate(tasks):
            prec = row.get("precision", "fp32")
            best = per_task_best.get(idx)
            if best is not None:
                best_fast_raw, best_fast_res = best
                single_accepted += 1
                out_fh.write(
                    json.dumps(
                        {
                            "task_id": row["task_id"],
                            "family": row.get("family", "unknown"),
                            "precision": prec,
                            "trajectory_type": "single_turn_fast",
                            "speedup": best_fast_res.speedup,
                            "messages": [
                                *build_kernel_prompt(row["reference_code"], precision=prec),
                                {"role": "assistant", "content": best_fast_raw},
                            ],
                        }
                    )
                    + "\n"
                )
                out_fh.flush()
            slow = per_task_slow.get(idx)
            if slow is not None:
                slow_cand, slow_res = slow
                feedback = _format_feedback(slow_res)
                rb_fh.write(
                    json.dumps(
                        {
                            "task_id": row["task_id"],
                            "family": row.get("family", "unknown"),
                            "precision": prec,
                            "reference_code": row["reference_code"],
                            "dynamic_shape_code": row.get("dynamic_shape_code", ""),
                            "prior_code": slow_cand,
                            "error_feedback": feedback,
                        }
                    )
                    + "\n"
                )
                rb_fh.flush()
                repair_bank_count += 1
                if best is None and args.repair_rounds > 0:
                    pending_repairs.append((row, slow_cand, slow_res))

        # Batched Turn-2+ repairs: vLLM pass -> batch compile + GPU verify
        for rep_round in range(args.repair_rounds):
            if not pending_repairs:
                break
            print(f"[SFT Repair Round {rep_round + 1}] Generating repairs for {len(pending_repairs)} tasks...")
            rep_msgs_list = [
                build_repair_prompt(
                    row["reference_code"], cur_code, _format_feedback(cur_res), precision=row.get("precision", "fp32")
                )
                for (row, cur_code, cur_res) in pending_repairs
            ]
            rep_think = args.thinking_mode == "on"
            rep_prompts = [render_chat_prompt(tokenizer, m, enable_thinking=rep_think) for m in rep_msgs_list]
            llm_rep = LLM(model=fast_model, dtype="bfloat16", gpu_memory_utilization=0.78, max_model_len=8192)
            rep_sampling = SamplingParams(n=2, temperature=0.5, top_p=0.95, max_tokens=args.max_tokens)
            rep_outs = llm_rep.generate(rep_prompts, rep_sampling)
            del llm_rep
            gc.collect()
            torch.cuda.empty_cache()

            rep_items: list[dict] = []
            rep_meta: list[tuple[int, str, str]] = []
            for r_idx, r_out in enumerate(rep_outs):
                row = pending_repairs[r_idx][0]
                prec = row.get("precision", "fp32")
                dyn_src = row.get("dynamic_shape_code", "")
                for ro in r_out.outputs:
                    code2 = extract_python_code(ro.text)
                    if not code2:
                        continue
                    rep_items.append(
                        {
                            "reference_code": row["reference_code"],
                            "candidate_code": code2,
                            "dynamic_shape_code": dyn_src,
                            "precision": prec,
                        }
                    )
                    rep_meta.append((r_idx, ro.text, code2))

            print(f"[SFT Repair Round {rep_round + 1}] Batch-verifying {len(rep_items)} repair candidates...")
            rep_results = verify_candidates_batch(
                rep_items,
                compile_workers=args.compile_workers,
                gpu_workers=args.workers,
                warmup=4,
                trials=12,
                timeout_s=85,
                require_cuda_inline=True,
            )

            rep_solved: dict[int, tuple[str, object]] = {}
            rep_next: dict[int, tuple[str, object]] = {}
            for (r_idx, raw2, code2), res2 in zip(rep_meta, rep_results):
                row, _cur_code, cur_res = pending_repairs[r_idx]
                fam = str(row.get("family", "")).lower()
                thresh = 0.80 if ("dag" in fam or "chain" in fam) else args.fast_threshold
                if res2.correct and (
                    res2.speedup >= thresh or (cur_res.correct and res2.speedup >= cur_res.speedup * 1.15)
                ):
                    prev = rep_solved.get(r_idx)
                    if prev is None or res2.speedup > prev[1].speedup:
                        rep_solved[r_idx] = (_condense_assistant_text(raw2), res2)
                else:
                    prev_n = rep_next.get(r_idx)
                    if prev_n is None or res2.reward > prev_n[1].reward:
                        rep_next[r_idx] = (code2, res2)

            next_pending: list[tuple[dict, str, object]] = []
            for r_idx, (row, _cur_code, _cur_res) in enumerate(pending_repairs):
                prec = row.get("precision", "fp32")
                r_msgs = rep_msgs_list[r_idx]
                if r_idx in rep_solved:
                    solved_rep, solved_res = rep_solved[r_idx]
                    repair_accepted += 1
                    out_fh.write(
                        json.dumps(
                            {
                                "task_id": f"{row['task_id']}_repair",
                                "family": row.get("family", "unknown"),
                                "precision": prec,
                                "trajectory_type": "multi_turn_repair",
                                "speedup": solved_res.speedup,
                                "messages": [
                                    *r_msgs,
                                    {"role": "assistant", "content": solved_rep},
                                ],
                            }
                        )
                        + "\n"
                    )
                    out_fh.flush()
                elif r_idx in rep_next:
                    next_code, next_res = rep_next[r_idx]
                    next_pending.append((row, next_code, next_res))
                    rb_fh.write(
                        json.dumps(
                            {
                                "task_id": row["task_id"],
                                "family": row.get("family", "unknown"),
                                "precision": prec,
                                "reference_code": row["reference_code"],
                                "dynamic_shape_code": row.get("dynamic_shape_code", ""),
                                "prior_code": next_code,
                                "error_feedback": _format_feedback(next_res),
                            }
                        )
                        + "\n"
                    )
                    rb_fh.flush()
                    repair_bank_count += 1
            pending_repairs = next_pending

    print(
        f"Collected single_turn_fast={single_accepted}, multi_turn_repair={repair_accepted} "
        f"-> {out_path}; exported {repair_bank_count} RL repair prompts -> {repair_bank_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
