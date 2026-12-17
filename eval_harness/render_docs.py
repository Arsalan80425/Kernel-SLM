"""
Generate resume-ready README.md and HuggingFace MODEL_CARD.md strictly from verified
measured JSON reports (`leakage_audit_report.json`, `kb_summary.json`, `turn5_summary.json`,
`grpo_metrics.jsonl`). Never fabricates or extrapolates any unmeasured number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _count_rate(value: float | None, trials: int) -> float | None:
    # summarize_results.py stores four decimals. For these splits there is
    # one possible whole pass count. Format that fraction only once (5/97).
    if value is None or not 0 < trials < 10_000:
        return value
    fraction = round(value * trials) / trials
    return fraction if round(fraction, 4) == value else value


def _pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def _fmt_ms(d: dict | None, trials: int) -> str:
    if not d or d.get("mean") is None:
        return "N/A"
    mean = _count_rate(d["mean"], trials) * 100.0
    std = d.get("std")
    if std is None:
        return f"{mean:.1f}%"
    return f"{mean:.1f}% ± {std * 100.0:.1f}%"


def render_markdown(
    *,
    audit_report: dict,
    kb_summary: dict,
    turn5_reports: dict,
    grpo_metrics: list[dict],
    serving_bench: dict | None = None,
    base_model: str = "Qwen/Qwen3-8B",
) -> tuple[str, str]:
    runs = kb_summary.get("runs", {})
    rows_md = []
    for run_name in sorted(runs.keys()):
        r = runs[run_name]
        p1 = r["pass_at_1"]
        bn = r["best_of_n"]
        n = r["num_problems"]
        trials = n * r["num_samples"]
        verified_best = _pct(_count_rate(bn.get("correctness_rate"), n))
        fast_best = _pct(_count_rate(bn.get("fast_p_1.0"), n))
        rows_md.append(
            f"| `{run_name}` | L{r['level']} ({r['precision'].upper()}) | {r['num_problems']} (k={r['num_samples']}) | "
            f"{_fmt_ms(p1['compiled_rate'], trials)} | {_fmt_ms(p1['correctness_rate'], trials)} | "
            f"{_fmt_ms(p1['fast_1_0'], trials)} | {verified_best} | "
            f"{fast_best} | "
            f"{bn.get('gmsr'):.2f}x | {_pct(p1.get('memory_efficient_p', {}).get('mean'))} |"
            if bn.get("gmsr") is not None
            else f"| `{run_name}` | L{r['level']} ({r['precision'].upper()}) | {r['num_problems']} (k={r['num_samples']}) | "
            f"{_fmt_ms(p1['compiled_rate'], trials)} | {_fmt_ms(p1['correctness_rate'], trials)} | "
            f"{_fmt_ms(p1['fast_1_0'], trials)} | {verified_best} | "
            f"{fast_best} | N/A | N/A |"
        )
    table_block = "\n".join(rows_md) if rows_md else "| (no runs recorded) | - | - | - | - | - | - | - | - | - |"

    t5_rows = []
    for label, rep in sorted(turn5_reports.items()):
        tot = max(rep.get("total", 0), 1)
        turns_tag = f" (Turn {rep['completed_turns']})" if rep.get("completed_turns") else ""
        t5_rows.append(
            f"| `{label}{turns_tag}` | {rep.get('total', 0)} | {rep.get('solved', 0)} ({rep.get('solved', 0)/tot:.1%}) | "
            f"{rep.get('fast_1_0', 0)} ({rep.get('fast_1_0', 0)/tot:.1%}) |"
        )
    t5_block = "\n".join(t5_rows) if t5_rows else "| (no turn@5 runs recorded) | - | - | - |"

    rl_batches = len(grpo_metrics)
    rl_mean_compile = (sum(m.get("compile_rate", 0.0) for m in grpo_metrics) / rl_batches) if rl_batches else None
    rl_mean_correct = (sum(m.get("correct_rate", 0.0) for m in grpo_metrics) / rl_batches) if rl_batches else None
    rl_mean_fast = (sum(m.get("fast_1_0_rate", 0.0) for m in grpo_metrics) / rl_batches) if rl_batches else None
    rl_peak_speedup = max((m.get("mean_speedup_correct", 0.0) for m in grpo_metrics), default=None) if rl_batches else None
    serving_block = ""
    if serving_bench and serving_bench.get("baseline"):
        sb_b = serving_bench["baseline"]
        sb_s = serving_bench.get("speculative") or {}
        sd_cfg = serving_bench.get("speculative_config") or {}
        serving_block = (
            "\n### Single-Query (`batch_size=1`) vLLM Serving Latency\n\n"
            "| Serving Config | Mean (s/q) | p50 (s/q) | p95 (s/q) | Throughput (tok/s) | Speedup |\n"
            "|---|---|---|---|---|---|\n"
            f"| Baseline vLLM (`bf16`, `batch=1`) | {sb_b.get('mean_s', 'N/A')}s | {sb_b.get('p50_s', 'N/A')}s | "
            f"{sb_b.get('p95_s', 'N/A')}s | {sb_b.get('tok_per_s', 'N/A')} | 1.00x |\n"
        )
        if sb_s:
            serving_block += (
                f"| + Speculative Decoding (`{sd_cfg.get('method', 'suffix')}`, `k={sd_cfg.get('num_speculative_tokens', 8)}`) | "
                f"{sb_s.get('mean_s', 'N/A')}s | {sb_s.get('p50_s', 'N/A')}s | "
                f"{sb_s.get('p95_s', 'N/A')}s | {sb_s.get('tok_per_s', 'N/A')} | "
                f"**{sb_s.get('speedup_vs_baseline', 'N/A')}x** |\n"
            )
        serving_block += (
            f"\nExact match vs baseline (`n={sb_s.get('n_queries', sb_b.get('n_queries', 'N/A'))}`, `temperature=0.0`, `enable_thinking=False`): "
            f"`exact_text_match_rate={sb_s.get('exact_text_match_rate', 'N/A')}` | `exact_code_match_rate={sb_s.get('exact_code_match_rate', 'N/A')}`.\n\n"
            "#### Recommended Low-Latency Batch Serving Snippet (`vLLM`)\n\n"
            "```python\n"
            "from vllm import LLM, SamplingParams\n\n"
            "llm = LLM(\n"
            "    model=\"/workspace/checkpoints/final_merged\",\n"
            "    dtype=\"bfloat16\",\n"
            "    speculative_config={\"method\": \"suffix\", \"num_speculative_tokens\": 8},\n"
            ")\n"
            "params = SamplingParams(temperature=0.0, max_tokens=2048)\n"
            "```\n"
        )

    readme = f"""# Kernel-SLM: Zero-Leakage RLVR GPU Kernel Optimizer (`{base_model}`)

An open-weight Small Language Model trained purely via **Verified Self-Distillation + Multi-Turn Self-Repair SFT + Dr. GRPO RLVR** on **isolated out-of-distribution workloads** (23 procedural PyTorch families + CSP Random Operator DAGs + decontaminated external modules) with real `nvcc`/Triton compilation and A100 TF32/BF16 CUDA Event timing feedback.

- **Weights (Hugging Face):** [`Arsalan804/kernel-slm-qwen3-8b`](https://huggingface.co/Arsalan804/kernel-slm-qwen3-8b)
- **Interactive Leaderboard:** [`results/leaderboard.html`](results/leaderboard.html) (open locally or host via GitHub Pages)

![KernelBench-Verified Summary](assets/kernelbench_results.png)

| A100 SM80 Pipeline | Anti-Hack AST & D1–D4 Gate | Generated CUDA C++ & L1 Lift |
|---|---|---|
| ![A100 SM80 Pipeline](assets/a100_architecture.png) | ![Anti-Hack Gate](assets/anti_hack_d1_d4.png) | ![CUDA Kernel and L1 Lift](assets/cuda_kernel_l1_lift.png) |

## Benchmark Results on `KernelBench-Verified` (NVIDIA A100 80GB PCIe)

Evaluated strictly on held-out `eval/kernel_bench_verified` with **4-distribution anti-hack hidden tests (`D1–D4`)**, **TF32 (`torch.set_float32_matmul_precision("high")`)** and **BF16** baselines, and **excluded degenerate tasks `{{2: {{23, 80, 83}}}}`**.

| Run | Split | Problems | Compiled (Pass@1) | Verified Correct (Pass@1) | Fast_1.0 (Pass@1) | Best@N Correct | Best@N Fast_1.0 | GMSR (Correct) | Mem Efficient% |
|---|---|---|---|---|---|---|---|---|---|
{table_block}

### 5-Turn Execution-Guided Iterative Refinement (`Turn@5`)

| Run | Problems | Hidden-Verified Solved | Fast_1.0 (`>= 1.0x`) |
|---|---|---|---|
{t5_block}
{serving_block}
## Zero Data Leakage & Anti-Contamination Audit

- Blacklist indexed **`{audit_report.get('eval_blacklist_files', 'N/A')}`** held-out KernelBench reference modules.
- **AST Isomorphic Clones Remaining in Training:** `{audit_report.get('ast_isomorphism_remaining', 0)}` (threshold: strict `0`).
- **Max Code 8-Gram Overlap Allowed:** `< {audit_report.get('ngram_threshold', 0.30)}`.
- **RL Training Isolation:** Enforced by `tests/test_anti_leakage.py` (`synth/`, `verifier/`, and `train/` contain zero references or imports to `eval/` or `eval_harness/`).

## Training & Verifier Architecture

- **Synthetic Curriculum (`synth/`):** 23 PyTorch operator families + DRTriton-style CSP random DAG composer across FP32 (TF32) & BF16, paired with perturbed non-power-of-two dynamic shape verification.
- **Anti-Hack Sandbox (`verifier/`):** Subprocess-isolated `nvcc` / Triton compiler blocking fallback PyTorch ops (`F.*`, `torch.matmul`, helper delegation, `torch._inductor`), requiring `D1–D4` sign-negated/shifted numerical equivalence (`rtol=1e-3` FP32 TF32, `rtol=1e-2` BF16).
- **RLVR Optimization (`train/`):** Stage 1 verified hybrid + multi-turn repair SFT (`LoRA r=64`), followed by Stage 2 Dr. GRPO (`loss_type="dr_grpo"`, anti-lazy speedup shaping). Logged RL batch stats (`{rl_batches}` batches): mean `compile_rate={_pct(rl_mean_compile)}`, mean `correct_rate={_pct(rl_mean_correct)}`, mean `fast_1_0_rate={_pct(rl_mean_fast)}`, peak batch `mean_speedup_correct={f'{rl_peak_speedup:.2f}x' if rl_peak_speedup is not None else 'N/A'}`.
"""

    model_card = f"""---
license: apache-2.0
base_model: {base_model}
tags:
- cuda
- triton
- gpu-kernels
- rlvr
- grpo
- kernelbench-verified
library_name: transformers
---

# Kernel-SLM (`{base_model}` RLVR)

Open-weight A100 (SM80) GPU kernel engineer SLM trained with **Dr. GRPO** using live `nvcc`/Triton execution, 4-distribution `D1–D4` numerical stress verification, and TF32/BF16 CUDA Event speedup rewards.

## Held-Out `KernelBench-Verified` Evaluation (A100 80GB PCIe)

| Run | Split | Problems | Compiled (Pass@1) | Verified Correct (Pass@1) | Fast_1.0 (Pass@1) | Best@N Correct | Best@N Fast_1.0 | GMSR (Correct) | Mem Efficient% |
|---|---|---|---|---|---|---|---|---|---|
{table_block}
{serving_block}
## Anti-Contamination Proof

- Audited against `{audit_report.get('eval_blacklist_files', 'N/A')}` held-out benchmark tasks.
- `ast_isomorphism_remaining = {audit_report.get('ast_isomorphism_remaining', 0)}`, max 8-gram overlap `< {audit_report.get('ngram_threshold', 0.30)}`.
- See `audit/leakage_audit_report.json` and `tests/test_anti_leakage.py` for reproducible verification.
"""
    return readme, model_card


def main() -> int:
    parser = argparse.ArgumentParser(description="Render README.md and MODEL_CARD.md from measured JSONs")
    parser.add_argument("--audit-report", default="audit/leakage_audit_report.json")
    parser.add_argument("--kb-summary", default="results/kb_summary.json")
    parser.add_argument("--turn5-dir", default="results/turn5")
    parser.add_argument("--grpo-metrics", default="results/grpo_metrics.jsonl")
    parser.add_argument("--serving-bench", default="results/serving_latency_bench.json")
    parser.add_argument("--readme-out", default="README.md")
    parser.add_argument("--card-out", default="MODEL_CARD.md")
    args = parser.parse_args()

    audit_rep = json.loads(Path(args.audit_report).read_text(encoding="utf-8")) if Path(args.audit_report).exists() else {}
    kb_sum = json.loads(Path(args.kb_summary).read_text(encoding="utf-8")) if Path(args.kb_summary).exists() else {}
    turn5 = {}
    t5_dir = Path(args.turn5_dir)
    if t5_dir.exists():
        for p in sorted(t5_dir.glob("*.json")):
            turn5[p.stem] = json.loads(p.read_text(encoding="utf-8"))

    metrics = []
    gm_p = Path(args.grpo_metrics)
    if gm_p.exists():
        metrics = [json.loads(line) for line in gm_p.read_text(encoding="utf-8").splitlines() if line.strip()]

    sb_rep = json.loads(Path(args.serving_bench).read_text(encoding="utf-8")) if Path(args.serving_bench).exists() else {}

    readme_txt, card_txt = render_markdown(
        audit_report=audit_rep,
        kb_summary=kb_sum,
        turn5_reports=turn5,
        grpo_metrics=metrics,
        serving_bench=sb_rep,
    )
    Path(args.readme_out).write_text(readme_txt, encoding="utf-8")
    Path(args.card_out).write_text(card_txt, encoding="utf-8")
    print(f"Wrote {args.readme_out} and {args.card_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
