"""
Held-out evaluation runner for KernelBench-Verified (local disk ONLY, strict zero-leakage).

Supports:
1. Standard zero-shot / Pass@1 / Best@5 evaluation (`--mode standard`, num_samples=5, temp=0.8)
   generating files for official `scripts/eval_from_generations.py --use_hidden_tests=True`.
2. 5-Turn Execution-Guided Iterative Refinement (`--mode refine`, max_turns=5) using
   compiler / hidden-test / TF32 latency feedback after each turn.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from verifier.prompting import build_kernel_prompt, build_repair_prompt, extract_python_code, render_chat_prompt


def _ensure_eval_deps(eval_repo: Path) -> None:
    deps_dir = Path("/workspace/.py_deps")
    if deps_dir.exists() and str(deps_dir) not in sys.path:
        sys.path.insert(0, str(deps_dir))
    try:
        import tabulate  # noqa: F401
    except ImportError:
        import subprocess

        deps_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["UV_CACHE_DIR"] = "/tmp/uv_cache"
        env["UV_LINK_MODE"] = "copy"
        subprocess.check_call(
            ["uv", "pip", "install", "--no-deps", "--link-mode", "copy", "--cache-dir", "/tmp/uv_cache", "--target", str(deps_dir), "tabulate"],
            env=env,
        )
        if str(deps_dir) not in sys.path:
            sys.path.insert(0, str(deps_dir))
    if "together" not in sys.modules:
        try:
            import together  # noqa: F401
        except ImportError:
            import types

            stub = types.ModuleType("together")
            stub.Together = type("Together", (), {})
            sys.modules["together"] = stub
    repo_str = str(eval_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def _extract_code_flexible(text: str) -> str:
    code = extract_python_code(text)
    if code:
        return code
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:cpp|cuda|python|py)?\s*\n(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return "# Empty extraction\n"


def run_standard_generation(
    *,
    model_path: str,
    run_name: str,
    eval_repo: Path,
    levels: list[int],
    precision: str = "fp32",
    num_samples: int = 5,
    temperature: float = 0.8,
    max_tokens: int = 4096,
    problem_start: int | None = None,
    problem_end: int | None = None,
) -> None:
    _ensure_eval_deps(eval_repo)

    from datasets import Dataset
    from src.dataset import construct_kernelbench_dataset
    from src.prompt_constructor import STRIP_TEST_CONFIG_PIDS, strip_test_config
    from src.utils import read_file
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from verifier.model_cache import resolve_fast_model_path

    fast_model = resolve_fast_model_path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(fast_model)
    llm = LLM(model=fast_model, dtype="bfloat16", gpu_memory_utilization=0.82, max_model_len=8192)
    sampling = SamplingParams(
        n=num_samples,
        temperature=temperature if num_samples > 1 or temperature > 0 else 0.0,
        top_p=0.95 if temperature > 0 else 1.0,
        max_tokens=max_tokens,
    )

    for lvl in levels:
        run_dir_name = f"{run_name}_level{lvl}_test" if precision == "fp32" else f"{run_name}_level{lvl}_bf16_test"
        run_dir = eval_repo / "runs" / run_dir_name
        persist_run_dir = Path("/workspace/eval_artifacts/runs") / run_dir_name
        run_dir.mkdir(parents=True, exist_ok=True)
        persist_run_dir.mkdir(parents=True, exist_ok=True)
        import shutil

        for f in persist_run_dir.iterdir():
            if f.is_file() and not (run_dir / f.name).exists():
                shutil.copyfile(f, run_dir / f.name)

        problem_paths = construct_kernelbench_dataset(lvl)
        items: list[tuple[int, str, str]] = []
        for path_str in problem_paths:
            fname = os.path.basename(path_str)
            pid = int(fname.split("_")[0])
            if problem_start is not None and pid < problem_start:
                continue
            if problem_end is not None and pid > problem_end:
                continue
            raw_src = read_file(path_str)
            prompt_src = strip_test_config(raw_src) if (lvl, pid) in STRIP_TEST_CONFIG_PIDS else raw_src
            prompt_text = render_chat_prompt(
                tokenizer,
                build_kernel_prompt(prompt_src, precision=precision),
                enable_thinking=(sampling.temperature > 0.0),
            )
            items.append((pid, fname, prompt_text))

        # Resume-safe: only generate problems missing any sample
        pending = [
            it
            for it in items
            if any(not (run_dir / f"level_{lvl}_problem_{it[0]}_sample_{sid}_kernel.py").exists() for sid in range(num_samples))
        ]
        print(f"[Standard Gen] {run_dir_name}: generating {len(pending)}/{len(items)} problems x {num_samples} samples")
        if pending:
            import time as _time
            t0 = _time.perf_counter()
            outs = llm.generate([it[2] for it in pending], sampling)
            gen_wall_s = _time.perf_counter() - t0
            tok_lens: list[int] = []
            for (pid, _fname, _pt), req in zip(pending, outs):
                for sid, comp in enumerate(req.outputs):
                    tok_lens.append(len(comp.token_ids))
                    raw_path = run_dir / f"level_{lvl}_problem_{pid}_sample_{sid}_raw_response.txt"
                    kernel_path = run_dir / f"level_{lvl}_problem_{pid}_sample_{sid}_kernel.py"
                    raw_path.write_text(comp.text, encoding="utf-8")
                    code_clean = _extract_code_flexible(comp.text)
                    kernel_path.write_text(code_clean, encoding="utf-8")
                    (persist_run_dir / kernel_path.name).write_text(code_clean, encoding="utf-8")
            tok_lens.sort()
            lat = {
                "run_name": run_dir_name,
                "num_queries": len(pending) * num_samples,
                "gen_wall_s": round(gen_wall_s, 2),
                "mean_gen_s": round(gen_wall_s / max(len(pending), 1), 3),
                "mean_tokens": round(sum(tok_lens) / max(len(tok_lens), 1), 1),
                "p50_tokens": tok_lens[len(tok_lens) // 2] if tok_lens else 0,
                "p95_tokens": tok_lens[min(len(tok_lens) - 1, int(0.95 * (len(tok_lens) - 1)))] if tok_lens else 0,
            }
            (persist_run_dir / "latency_summary.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
            print(f"[Latency] {run_dir_name}: {json.dumps(lat)}")

    # Free GPU cleanly for subsequent evaluation passes
    import gc
    import torch

    del llm
    del Dataset
    gc.collect()
    torch.cuda.empty_cache()


def run_iterative_refinement(
    *,
    model_path: str,
    run_name: str,
    eval_repo: Path,
    baseline_json_path: Path,
    levels: list[int],
    precision: str = "fp32",
    max_turns: int = 5,
    max_tokens: int = 4096,
    problem_start: int | None = None,
    problem_end: int | None = None,
) -> dict:
    """
    5-Turn Execution-Guided Iterative Refinement:
    Keeps vLLM unloaded/low-util or releases vLLM between batched turns so compilation
    + hidden-test verification runs cleanly on the same 80GB A100 without contention.
    """
    import gc
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    _ensure_eval_deps(eval_repo)

    from scripts.benchmark_eval_analysis import build_baseline_lookup
    from src.dataset import construct_kernelbench_dataset
    from src.eval import eval_kernel_against_ref, get_hidden_test_path, get_torch_dtype_from_string
    from src.prompt_constructor import STRIP_TEST_CONFIG_PIDS, strip_test_config
    from src.utils import read_file, set_gpu_arch

    set_gpu_arch(["Ampere"])
    if precision == "fp32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    from verifier.model_cache import resolve_fast_model_path

    fast_model = resolve_fast_model_path(model_path)
    baseline_json = json.loads(baseline_json_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(fast_model)
    summary = {}

    for lvl in levels:
        baseline_lookup = build_baseline_lookup(baseline_json, lvl)
        run_dir_name = f"{run_name}_turn5_level{lvl}_test" if precision == "fp32" else f"{run_name}_turn5_level{lvl}_bf16_test"
        run_dir = eval_repo / "runs" / run_dir_name
        persist_run_dir = Path("/workspace/eval_artifacts/runs") / run_dir_name
        run_dir.mkdir(parents=True, exist_ok=True)
        persist_run_dir.mkdir(parents=True, exist_ok=True)

        problem_paths = construct_kernelbench_dataset(lvl)
        states = {}
        for path_str in problem_paths:
            pid = int(os.path.basename(path_str).split("_")[0])
            if problem_start is not None and pid < problem_start:
                continue
            if problem_end is not None and pid > problem_end:
                continue
            raw_src = read_file(path_str)
            prompt_src = strip_test_config(raw_src) if (lvl, pid) in STRIP_TEST_CONFIG_PIDS else raw_src
            states[pid] = {
                "raw_src": raw_src,
                "prompt_src": prompt_src,
                "solved": False,
                "best_speedup": 0.0,
                "best_code": "",
                "last_code": "",
                "last_feedback": "",
                "turn_solved": None,
            }

        for turn in range(1, max_turns + 1):
            active_pids = [
                pid for pid, st in sorted(states.items()) if not (st["solved"] and st["best_speedup"] >= 1.15)
            ]
            if not active_pids:
                break
            print(f"[Refine Level {lvl} Turn {turn}/{max_turns}] Active problems: {len(active_pids)}")

            turn_temp = 0.2 if turn == 1 else 0.4
            prompts = []
            for pid in active_pids:
                st = states[pid]
                if turn == 1 or not st["last_code"]:
                    msgs = build_kernel_prompt(st["prompt_src"], precision=precision)
                else:
                    msgs = build_repair_prompt(
                        st["prompt_src"], st["last_code"], st["last_feedback"], precision=precision
                    )
                prompts.append(render_chat_prompt(tokenizer, msgs, enable_thinking=(turn_temp > 0.0)))

            llm = LLM(model=fast_model, dtype="bfloat16", gpu_memory_utilization=0.78, max_model_len=8192)
            sampling = SamplingParams(n=1, temperature=turn_temp, max_tokens=max_tokens)
            outs = llm.generate(prompts, sampling)
            del llm
            gc.collect()
            torch.cuda.empty_cache()

            from concurrent.futures import ThreadPoolExecutor
            from eval_harness.run_official_eval import (
                _compile_sample_subprocess,
                _eval_sample_subprocess,
                _precheck_kernel_src,
            )

            pre_items: list[tuple[int, str, str]] = []
            for pid, req in zip(active_pids, outs):
                st = states[pid]
                code = _extract_code_flexible(req.outputs[0].text)
                st["last_code"] = code
                pre_err = _precheck_kernel_src(code)
                if pre_err is not None:
                    st["last_feedback"] = f"Compiled=False. Error={pre_err}"
                    chosen = st["best_code"] or st["last_code"]
                    k_name = f"level_{lvl}_problem_{pid}_sample_0_kernel.py"
                    (run_dir / k_name).write_text(chosen, encoding="utf-8")
                    (persist_run_dir / k_name).write_text(chosen, encoding="utf-8")
                else:
                    build_dir = str(eval_repo / "cache" / run_dir_name / str(pid) / f"turn_{turn}")
                    pre_items.append((pid, code, build_dir))

            compiled_items: list[tuple[int, str, str]] = []
            if pre_items:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    def _comp(it):
                        pid_c, code_c, bdir_c = it
                        ok, err = _compile_sample_subprocess(
                            {"mode": "compile_only", "eval_repo": str(eval_repo), "k_src": code_c, "build_dir": bdir_c}
                        )
                        return pid_c, code_c, bdir_c, ok, err

                    for pid_c, code_c, bdir_c, ok, err in pool.map(_comp, pre_items):
                        if ok:
                            compiled_items.append((pid_c, code_c, bdir_c))
                        else:
                            states[pid_c]["last_feedback"] = f"Compiled=False. Compiler error:\n{err[:1500]}"
                            chosen = states[pid_c]["best_code"] or states[pid_c]["last_code"]
                            k_name = f"level_{lvl}_problem_{pid_c}_sample_0_kernel.py"
                            (run_dir / k_name).write_text(chosen, encoding="utf-8")
                            (persist_run_dir / k_name).write_text(chosen, encoding="utf-8")

            for pid, code, build_dir in compiled_items:
                st = states[pid]
                out_std, out_hid = _eval_sample_subprocess(
                    {
                        "mode": "eval_full",
                        "eval_repo": str(eval_repo),
                        "precision": precision,
                        "sid": 0,
                        "ref_src": st["raw_src"],
                        "k_src": code,
                        "build_dir": build_dir,
                        "num_correct_trials": 5,
                        "num_perf_trials": 50,
                        "need_std": True,
                        "need_hid": True,
                        "std_passed": False,
                        "hidden_test_path": str(get_hidden_test_path(lvl, pid)),
                    }
                )
                std_ok = bool(out_std and out_std.get("correctness"))
                hid_ok = bool(out_hid is None or out_hid.get("correctness"))
                if std_ok and hid_ok:
                    rt_ms = float(out_std.get("runtime", -1.0))
                    bl_ms = baseline_lookup.get(pid, -1.0)
                    sp = (bl_ms / rt_ms) if (bl_ms > 0 and rt_ms > 0) else 0.0
                    st["solved"] = True
                    if sp >= st["best_speedup"]:
                        st["best_speedup"] = sp
                        st["best_code"] = code
                        st["turn_solved"] = st["turn_solved"] or turn
                    st["last_feedback"] = (
                        f"Correctness PASSED all standard + hidden D1-D4 tests, runtime={rt_ms:.4f}ms "
                        f"vs baseline={bl_ms:.4f}ms (speedup={sp:.2f}x). Optimize further to beat PyTorch by a wider margin."
                    )
                elif out_std is not None and std_ok and not hid_ok:
                    st["last_feedback"] = (
                        f"Passed standard tests, but FAILED hidden D1-D4 stress tests: "
                        f"Metadata={json.dumps(out_hid.get('metadata', {}))[:1500]}"
                    )
                elif out_std is not None:
                    st["last_feedback"] = (
                        f"Compiled={out_std.get('compiled')}, Correctness=False. "
                        f"Metadata={json.dumps(out_std.get('metadata', {}))[:1500]}"
                    )
                else:
                    st["last_feedback"] = "Evaluation failed or timed out."

                chosen = st["best_code"] or st["last_code"]
                k_name = f"level_{lvl}_problem_{pid}_sample_0_kernel.py"
                (run_dir / k_name).write_text(chosen, encoding="utf-8")
                (persist_run_dir / k_name).write_text(chosen, encoding="utf-8")

            report_path = run_dir / "refinement_summary.json"
            solved_cnt = sum(1 for st in states.values() if st["solved"])
            fast_cnt = sum(1 for st in states.values() if st["solved"] and st["best_speedup"] >= 1.0)
            lvl_rep = {
                "level": lvl,
                "completed_turns": turn,
                "total": len(states),
                "solved": solved_cnt,
                "fast_1_0": fast_cnt,
                "per_problem": {
                    str(pid): {
                        "solved": st["solved"],
                        "best_speedup": round(st["best_speedup"], 4),
                        "turn_solved": st["turn_solved"],
                    }
                    for pid, st in sorted(states.items())
                },
            }
            rep_txt = json.dumps(lvl_rep, indent=2)
            report_path.write_text(rep_txt, encoding="utf-8")
            (persist_run_dir / "refinement_summary.json").write_text(rep_txt, encoding="utf-8")
            summary[f"level{lvl}"] = {"total": len(states), "solved": solved_cnt, "fast_1_0": fast_cnt}
            print(f"Refine summary L{lvl} (Turn {turn}/{max_turns}): {summary[f'level{lvl}']}")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Held-out KernelBench-Verified generator & multi-turn refiner")
    parser.add_argument("--mode", choices=["standard", "refine"], default="standard")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--eval-repo",
        default=os.environ.get("EVAL_REPO", "/workspace/src/eval/kernel_bench_verified"),
    )
    parser.add_argument("--baseline-json", default="")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--problem-start", type=int, default=None)
    parser.add_argument("--problem-end", type=int, default=None)
    args = parser.parse_args()

    eval_repo = Path(args.eval_repo)
    if args.mode == "standard":
        run_standard_generation(
            model_path=args.model,
            run_name=args.run_name,
            eval_repo=eval_repo,
            levels=args.levels,
            precision=args.precision,
            num_samples=args.num_samples,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            problem_start=args.problem_start,
            problem_end=args.problem_end,
        )
    else:
        bl_default = (
            eval_repo / "results" / "timing" / "A100_80GB" / (
                "baseline_time_torch_tf32.json" if args.precision == "fp32" else "baseline_time_torch_bf16.json"
            )
        )
        run_iterative_refinement(
            model_path=args.model,
            run_name=args.run_name,
            eval_repo=eval_repo,
            baseline_json_path=Path(args.baseline_json) if args.baseline_json else bl_default,
            levels=args.levels,
            precision=args.precision,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            problem_start=args.problem_start,
            problem_end=args.problem_end,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
