"""Benchmark single-query (batch_size=1) vLLM serving latency with/without lossless speculative decoding."""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

from verifier.model_cache import resolve_fast_model_path
from verifier.prompting import build_kernel_prompt, extract_python_code, render_chat_prompt


def _load_sample_prompts(kb_root: Path, n_tasks: int = 20) -> list[dict]:
    items: list[dict] = []
    for level in (1, 2):
        lvl_dir = kb_root / f"level{level}"
        if not lvl_dir.exists():
            continue
        files = sorted(lvl_dir.glob("*.py"))[: max(1, n_tasks // 2)]
        for f in files:
            items.append(
                {
                    "problem": f.name,
                    "level": level,
                    "reference_code": f.read_text(encoding="utf-8"),
                }
            )
    return items[:n_tasks]


def _run_sequential_b1(llm, prompts: list[str], sampling_params) -> dict:
    # Warmup 2 queries so CUDA graphs / JIT kernels are warm before timing
    for p in prompts[:2]:
        llm.generate([p], sampling_params)

    latencies: list[float] = []
    token_counts: list[int] = []
    texts: list[str] = []
    codes: list[str] = []

    for p in prompts:
        t0 = time.perf_counter()
        out = llm.generate([p], sampling_params)
        dt = time.perf_counter() - t0
        gen = out[0].outputs[0]
        latencies.append(dt)
        token_counts.append(len(gen.token_ids))
        texts.append(gen.text)
        codes.append(extract_python_code(gen.text))

    s_lat = sorted(latencies)
    p50_idx = min(len(s_lat) - 1, int(0.50 * len(s_lat)))
    p95_idx = min(len(s_lat) - 1, int(0.95 * len(s_lat)))
    total_s = sum(latencies)
    total_toks = sum(token_counts)
    return {
        "n_queries": len(prompts),
        "mean_s": round(statistics.mean(latencies), 4),
        "p50_s": round(s_lat[p50_idx], 4),
        "p95_s": round(s_lat[p95_idx], 4),
        "mean_tokens": round(statistics.mean(token_counts), 1),
        "tok_per_s": round(total_toks / max(total_s, 1e-6), 2),
        "_texts": texts,
        "_codes": codes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark vLLM batch_size=1 serving latency + speculative decoding")
    parser.add_argument("--model", default="/workspace/checkpoints/final_merged")
    default_kb_root = str(Path(os.environ.get("EVAL_REPO", "/tmp/eval_src/eval/kernel_bench_verified")) / "KernelBench")
    parser.add_argument("--kb-root", default=default_kb_root)
    parser.add_argument("--n-tasks", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=2560)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output", default="/workspace/eval_runs/serving_latency_bench.json")
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    fast_model = resolve_fast_model_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(fast_model)
    tasks = _load_sample_prompts(Path(args.kb_root), n_tasks=args.n_tasks)
    enable_thinking = args.temperature > 0.0
    prompts = [
        render_chat_prompt(
            tokenizer,
            build_kernel_prompt(t["reference_code"], precision="fp32"),
            enable_thinking=enable_thinking,
        )
        for t in tasks
    ]
    sampling = SamplingParams(temperature=args.temperature, top_p=1.0 if args.temperature == 0.0 else 0.95, max_tokens=args.max_tokens)

    print(f"[ServingBench] Baseline vLLM (batch_size=1, n={len(prompts)}, enable_thinking={enable_thinking})...")
    llm_base = LLM(model=fast_model, dtype="bfloat16", gpu_memory_utilization=0.82, max_model_len=8192)
    base_res = _run_sequential_b1(llm_base, prompts, sampling)
    base_codes = base_res.pop("_codes")
    base_texts = base_res.pop("_texts")
    del llm_base
    gc.collect()
    torch.cuda.empty_cache()

    spec_res = None
    spec_method_used = None
    spec_error = None
    for spec_cfg in (
        {"method": "suffix", "num_speculative_tokens": 8},
        {"method": "ngram", "num_speculative_tokens": 8, "prompt_lookup_max": 4},
    ):
        try:
            print(f"[ServingBench] Testing speculative_config={spec_cfg}...")
            llm_spec = LLM(
                model=fast_model,
                dtype="bfloat16",
                gpu_memory_utilization=0.82,
                max_model_len=8192,
                speculative_config=spec_cfg,
            )
            spec_res = _run_sequential_b1(llm_spec, prompts, sampling)
            spec_codes = spec_res.pop("_codes")
            spec_texts = spec_res.pop("_texts")
            spec_method_used = spec_cfg
            exact_text = sum(1 for a, b in zip(base_texts, spec_texts) if a == b)
            exact_code = sum(1 for a, b in zip(base_codes, spec_codes) if a == b)
            spec_res["exact_text_match_rate"] = round(exact_text / max(1, len(prompts)), 4)
            spec_res["exact_code_match_rate"] = round(exact_code / max(1, len(prompts)), 4)
            spec_res["speedup_vs_baseline"] = round(
                base_res["mean_s"] / max(spec_res["mean_s"], 1e-6), 3
            )
            del llm_spec
            gc.collect()
            torch.cuda.empty_cache()
            break
        except Exception as exc:
            spec_error = f"{spec_cfg}: {exc}"
            print(f"[ServingBench] Speculative config failed ({spec_error})")
            gc.collect()
            torch.cuda.empty_cache()

    report = {
        "model": args.model,
        "temperature": args.temperature,
        "enable_thinking": enable_thinking,
        "baseline": base_res,
        "speculative_config": spec_method_used,
        "speculative": spec_res,
        "speculative_error": spec_error if spec_res is None else None,
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
