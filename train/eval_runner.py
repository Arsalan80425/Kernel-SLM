"""
Held-out synthetic validation runner (strictly isolated from held-out eval benchmarks).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from verifier.prompting import build_kernel_prompt, extract_python_code, render_chat_prompt
from verifier.sandbox import verify_candidates_batch


def evaluate_synth_val(
    *,
    model_path: str,
    val_jsonl: str = "/workspace/data/synth/val.jsonl",
    max_tasks: int = 80,
    output_json: str = "/workspace/eval_runs/synth_val_report.json",
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from verifier.model_cache import resolve_fast_model_path

    rows = [
        json.loads(line)
        for line in Path(val_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:max_tasks]
    fast_model = resolve_fast_model_path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(fast_model)
    llm = LLM(model=fast_model, dtype="bfloat16", gpu_memory_utilization=0.78, max_model_len=8192)
    sampling = SamplingParams(
        n=1,
        temperature=temperature,
        top_p=0.95 if temperature > 0.0 else 1.0,
        max_tokens=max_tokens,
    )

    prompts = [
        render_chat_prompt(
            tokenizer,
            build_kernel_prompt(r["reference_code"], precision=r.get("precision", "fp32")),
            enable_thinking=(temperature > 0.0),
        )
        for r in rows
    ]
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sampling)
    gen_wall_s = time.perf_counter() - t0

    comp_tok_lens = sorted(len(req.outputs[0].token_ids) for req in outs)
    mean_toks = round(sum(comp_tok_lens) / max(len(comp_tok_lens), 1), 1)
    p50_toks = comp_tok_lens[len(comp_tok_lens) // 2] if comp_tok_lens else 0
    p95_toks = comp_tok_lens[min(len(comp_tok_lens) - 1, int(0.95 * (len(comp_tok_lens) - 1)))] if comp_tok_lens else 0

    # Free vLLM before fast split batch verification
    import gc
    import torch
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    batch_items = []
    batch_indices = []
    for i, (row, req) in enumerate(zip(rows, outs)):
        code = extract_python_code(req.outputs[0].text)
        if code:
            batch_items.append(
                {
                    "reference_code": row["reference_code"],
                    "candidate_code": code,
                    "dynamic_shape_code": row.get("dynamic_shape_code", ""),
                    "precision": row.get("precision", "fp32"),
                }
            )
            batch_indices.append(i)

    from verifier.sandbox import VerificationResult, compute_grpo_reward
    mapped = [None] * len(rows)
    if batch_items:
        v_res = verify_candidates_batch(batch_items, compile_workers=12, gpu_workers=4, warmup=10, trials=40, timeout_s=90, require_cuda_inline=True)
        for bi, vr in zip(batch_indices, v_res):
            mapped[bi] = vr

    results = []
    compiled_cnt = 0
    correct_cnt = 0
    fast_cnt = 0
    for idx, (row, req) in enumerate(zip(rows, outs)):
        res = mapped[idx]
        if res is None:
            res = VerificationResult(ast_ok=False, error="Empty code output")
            res.reward = compute_grpo_reward(res)
        compiled_cnt += int(res.compiled)
        correct_cnt += int(res.correct)
        fast_cnt += int(res.correct and res.speedup >= 1.0)
        results.append(
            {
                "task_id": row["task_id"],
                "family": row["family"],
                "precision": row.get("precision", "fp32"),
                "completion_tokens": len(req.outputs[0].token_ids),
                "ast_ok": res.ast_ok,
                "compiled": res.compiled,
                "correct": res.correct,
                "speedup": res.speedup,
                "memory_ratio": res.memory_ratio,
                "reward": res.reward,
                "error": res.error[:300],
            }
        )

    summary = {
        "model": model_path,
        "temperature": temperature,
        "total": len(rows),
        "compiled_rate": round(compiled_cnt / max(len(rows), 1), 4),
        "correct_rate": round(correct_cnt / max(len(rows), 1), 4),
        "fast_p_rate": round(fast_cnt / max(len(rows), 1), 4),
        "mean_speedup_correct": round(
            sum(r["speedup"] for r in results if r["correct"]) / max(correct_cnt, 1), 4
        ),
        "latency": {
            "gen_wall_s": round(gen_wall_s, 2),
            "mean_gen_s": round(gen_wall_s / max(len(rows), 1), 3),
            "mean_tokens": mean_toks,
            "p50_tokens": p50_toks,
            "p95_tokens": p95_toks,
        },
        "results": results,
    }
    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Kernel-SLM on held-out synthetic split")
    parser.add_argument("--model", required=True)
    parser.add_argument("--val-jsonl", default="/workspace/data/synth/val.jsonl")
    parser.add_argument("--max-tasks", type=int, default=80)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output", default="/workspace/eval_runs/synth_val_report.json")
    args = parser.parse_args()
    evaluate_synth_val(
        model_path=args.model,
        val_jsonl=args.val_jsonl,
        max_tasks=args.max_tasks,
        output_json=args.output,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
