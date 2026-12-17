"""
Generate authentic NVIDIA A100 80GB PyTorch eager baseline timing + peak_memory JSON files
inside `eval/kernel_bench_verified/results/timing/<hardware>/` for both TF32 (fp32) and BF16.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import torch


def _ensure_eval_deps() -> None:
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

    # eval/src/utils.py imports `from together import Together` at module import time even for local eval
    if "together" not in sys.modules:
        try:
            import together  # noqa: F401
        except ImportError:
            import types

            stub = types.ModuleType("together")
            stub.Together = type("Together", (), {})
            sys.modules["together"] = stub


def _install_eval_repo(eval_repo: Path) -> None:
    _ensure_eval_deps()
    repo_str = str(eval_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


def measure_level_baselines(
    *,
    eval_repo: Path,
    precision: str,
    levels: list[int],
    num_warmup: int = 5,
    num_trials: int = 50,
    out_file: Path,
    mirror_file: Path | None = None,
) -> dict:
    _install_eval_repo(eval_repo)
    from src.dataset import construct_kernelbench_dataset
    from src.eval import (
        _process_input_tensor,
        get_memory_stats,
        get_timing_stats,
        get_torch_dtype_from_string,
        load_original_model_and_inputs,
        set_seed,
    )

    assert torch.cuda.is_available(), "CUDA required for A100 baseline profiling"
    device = torch.device("cuda:0")
    dtype = get_torch_dtype_from_string(precision)

    if precision == "fp32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_float32_matmul_precision("highest")

    results: dict[str, dict[str, dict | None]] = {}
    for cand in (out_file, mirror_file):
        if cand is not None and cand.exists():
            try:
                results = json.loads(cand.read_text(encoding="utf-8"))
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
                break
            except Exception:
                results = {}

    for lvl in levels:
        lvl_key = f"level{lvl}"
        level_map = results.get(lvl_key, {})
        dataset = construct_kernelbench_dataset(lvl)
        print(f"=== Profiling {lvl_key} ({len(dataset)} problems, precision={precision}) ===")

        for path_str in dataset:
            fname = os.path.basename(path_str)
            if fname in level_map and level_map[fname] is not None and "peak_memory" in level_map[fname]:
                continue
            src = Path(path_str).read_text(encoding="utf-8")
            ctx: dict = {}
            try:
                Model, get_init_inputs, get_inputs = load_original_model_and_inputs(src, ctx)
                set_seed(42)

                def _cast(item):
                    if isinstance(item, torch.Tensor):
                        t = item.to(device=device)
                        return t.to(dtype=dtype) if t.is_floating_point() else t
                    return item

                init_inputs = [_cast(x) for x in get_init_inputs()]
                inputs = [_cast(x) for x in get_inputs()]
                with torch.no_grad():
                    set_seed(42)
                    model = Model(*init_inputs).to(device=device, dtype=dtype).eval()

                    # Warmup
                    for _ in range(num_warmup):
                        _ = model(*inputs)
                    torch.cuda.synchronize(device)

                    # Timing via CUDA Events (recorded in milliseconds inside stats, matching KernelBench format)
                    times_ms: list[float] = []
                    for _ in range(num_trials):
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        start_ev.record()
                        _ = model(*inputs)
                        end_ev.record()
                        torch.cuda.synchronize(device)
                        times_ms.append(start_ev.elapsed_time(end_ev))

                    stats = get_timing_stats(times_ms, device=device)
                    # Peak memory above static model parameter footprint
                    base_mem = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    _ = model(*inputs)
                    torch.cuda.synchronize(device)
                    peak_total = torch.cuda.max_memory_allocated(device)
                    mem_stats = get_memory_stats(model, *inputs, device=device)
                    stats["peak_memory"] = float(max(peak_total, mem_stats["peak_bytes"]))
                    stats["peak_delta_bytes"] = float(max(0, peak_total - base_mem))
                    level_map[fname] = stats
            except Exception as exc:
                print(f"  [WARN] {lvl_key}/{fname} failed baseline ({precision}): {exc}")
                level_map[fname] = None
            finally:
                del ctx
                gc.collect()
                torch.cuda.empty_cache()

            # Incremental save so long runs never lose progress
            results[lvl_key] = level_map
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

        results[lvl_key] = level_map
        ok_count = sum(1 for v in level_map.values() if v is not None)
        print(f"  Completed {lvl_key}: {ok_count}/{len(dataset)} valid baselines")

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if mirror_file is not None:
        mirror_file.parent.mkdir(parents=True, exist_ok=True)
        mirror_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile PyTorch TF32 & BF16 baselines on A100")
    parser.add_argument(
        "--eval-repo",
        default=os.environ.get("EVAL_REPO", "/workspace/src/eval/kernel_bench_verified"),
    )
    parser.add_argument("--hardware", default="A100_80GB")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=50)
    args = parser.parse_args()

    eval_repo = Path(args.eval_repo)
    for precision, fname in [
        ("fp32", "baseline_time_torch_tf32.json"),
        ("bf16", "baseline_time_torch_bf16.json"),
    ]:
        out_path = eval_repo / "results" / "timing" / args.hardware / fname
        mirror_path = Path("/workspace/results/timing") / args.hardware / fname
        measure_level_baselines(
            eval_repo=eval_repo,
            precision=precision,
            levels=args.levels,
            num_warmup=args.warmup,
            num_trials=args.trials,
            out_file=out_path,
            mirror_file=mirror_path,
        )
    print("ALL_BASELINES_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
