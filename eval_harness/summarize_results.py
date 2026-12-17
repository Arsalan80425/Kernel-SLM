"""
Generate official KernelBench-Verified comparison tables across A100_80GB runs
(Pass@1 mean±std, Best@5, 5-Turn Refinement, Memory Ratio, and Speedup),
excluding degenerate PIDs `EXCLUDED_PIDS = {2: {23, 80, 83}}`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

EXCLUDED_PIDS = {2: {23, 80, 83}}


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize KernelBench-Verified runs")
    parser.add_argument(
        "--eval-repo",
        default=os.environ.get("EVAL_REPO", "/workspace/src/eval/kernel_bench_verified"),
    )
    parser.add_argument("--hardware", default="A100_80GB")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--runs", nargs="+", required=True, help="Model prefixes e.g. qwen3_slm_base qwen3_slm_sft qwen3_slm_rl")
    parser.add_argument("--timing-dir", default="/workspace/results/timing")
    parser.add_argument("--runs-dir", default="/workspace/eval_artifacts/runs")
    parser.add_argument("--out-json", default="/workspace/eval_runs/kb_summary.json")
    args = parser.parse_args()

    eval_repo = Path(args.eval_repo).resolve()
    import shutil

    if Path(args.timing_dir).exists():
        shutil.copytree(args.timing_dir, eval_repo / "results" / "timing", dirs_exist_ok=True, copy_function=shutil.copyfile)
    if Path(args.runs_dir).exists():
        shutil.copytree(args.runs_dir, eval_repo / "runs", dirs_exist_ok=True, copy_function=shutil.copyfile)
    deps_dir = Path("/workspace/.py_deps")
    if deps_dir.exists() and str(deps_dir) not in sys.path:
        sys.path.insert(0, str(deps_dir))
    if "together" not in sys.modules:
        try:
            import together  # noqa: F401
        except ImportError:
            import types

            stub = types.ModuleType("together")
            stub.Together = type("Together", (), {})
            sys.modules["together"] = stub
    sys.path.insert(0, str(eval_repo.resolve()))
    os.chdir(eval_repo)

    from scripts.benchmark_eval_analysis import (
        build_baseline_lookup,
        build_baseline_memory_lookup,
        compute_best_of_n_metrics,
        compute_sample_metrics,
        merge_hidden_eval,
        parse_eval_results,
        patch_sample,
    )
    from src.dataset import construct_kernelbench_dataset

    summary: dict = {"hardware": args.hardware, "runs": {}}
    p_values = [0.0, 0.5, 0.8, 1.0, 1.5, 2.0]

    for precision, bl_file, suffix in [
        ("fp32", "baseline_time_torch_tf32.json", "_test"),
        ("bf16", "baseline_time_torch_bf16.json", "_bf16_test"),
    ]:
        bl_path = eval_repo / "results" / "timing" / args.hardware / bl_file
        if not bl_path.exists():
            print(f"[WARN] Missing baseline: {bl_path}")
            continue
        bl_json = json.loads(bl_path.read_text(encoding="utf-8"))

        for model_prefix in args.runs:
            for lvl in args.levels:
                run_name = f"{model_prefix}_level{lvl}{suffix}"
                run_dir = eval_repo / "runs" / run_name
                std_path = run_dir / "eval_results.json"
                hid_path = run_dir / "eval_results_hidden.json"
                if not std_path.exists() or std_path.stat().st_size == 0:
                    continue

                std_res = json.loads(std_path.read_text(encoding="utf-8"))
                hid_res = (
                    json.loads(hid_path.read_text(encoding="utf-8"))
                    if (hid_path.exists() and hid_path.stat().st_size > 0)
                    else None
                )
                merged = merge_hidden_eval(std_res, hid_res) if hid_res is not None else std_res

                bl_lookup = build_baseline_lookup(bl_json, lvl)
                bl_mem_lookup = build_baseline_memory_lookup(bl_json, lvl)
                total_ds = len(construct_kernelbench_dataset(lvl))
                all_pids = [
                    pid
                    for pid in range(1, total_ds + 1)
                    if pid not in EXCLUDED_PIDS.get(lvl, set()) and pid in bl_lookup
                ]

                by_sample, _, sample_ids = parse_eval_results(merged)
                per_sample = []
                for sid in sample_ids:
                    patched = patch_sample(dict(by_sample[sid]), all_pids)
                    per_sample.append(
                        compute_sample_metrics(patched, all_pids, bl_lookup, p_values, bl_mem_lookup)
                    )

                best_n = compute_best_of_n_metrics(by_sample, all_pids, bl_lookup, sample_ids, p_values)

                def _ms(k: str) -> dict:
                    vals = [m[k] for m in per_sample if k in m and m[k] is not None]
                    if not vals:
                        return {"mean": None, "std": None}
                    return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

                rec = {
                    "precision": precision,
                    "level": lvl,
                    "num_problems": len(all_pids),
                    "num_samples": len(sample_ids),
                    "hidden_gated": hid_path.exists(),
                    "pass_at_1": {
                        "compiled_rate": _ms("compiled_rate"),
                        "correctness_rate": _ms("correctness_rate"),
                        "fast_0": _ms("fast_p_0.0"),
                        "fast_1_0": _ms("fast_p_1.0"),
                        "fast_1_5": _ms("fast_p_1.5"),
                        "fast_2_0": _ms("fast_p_2.0"),
                        "gmsr": _ms("gmsr"),
                        "avg_speedup": _ms("avg_speedup"),
                        "memory_efficient_p": _ms("memory_efficient_p"),
                        "gmr": _ms("gmr"),
                    },
                    "best_of_n": {k: (round(float(v), 4) if v is not None else None) for k, v in best_n.items()},
                }
                summary["runs"][run_name] = rec
                p1_comp = rec["pass_at_1"]["compiled_rate"]["mean"]
                p1_corr = rec["pass_at_1"]["correctness_rate"]["mean"]
                p1_f1 = rec["pass_at_1"]["fast_1_0"]["mean"]
                bn_corr = rec["best_of_n"].get("correctness_rate")
                bn_f1 = rec["best_of_n"].get("fast_p_1.0")
                bn_gmsr = rec["best_of_n"].get("gmsr")
                gmsr_s = f"{bn_gmsr:.2f}x" if bn_gmsr is not None else "N/A"
                print(
                    f"[{run_name}] N={len(all_pids)} k={len(sample_ids)} | "
                    f"Compile={(p1_comp or 0):.1%} | "
                    f"VerifiedPass@1={(p1_corr or 0):.1%} | "
                    f"Fast_1.0={(p1_f1 or 0):.1%} | "
                    f"Best@{len(sample_ids)} Corr={(bn_corr or 0):.1%} "
                    f"Fast_1.0={(bn_f1 or 0):.1%} "
                    f"GMSR={gmsr_s}"
                )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
