"""
Fast official KernelBench-Verified evaluator wrapper.

Runs `eval_kernel_against_ref` (`gpu_arch=['Ampere']`, TF32 enabled for `fp32`,
BF16 for `bf16`) to populate `eval_results.json` (runtime + peak_memory), then runs
official `hidden_test_path` (4-distribution D1-D4 anti-hack verification) on every
standard-correct candidate to populate `eval_results_hidden.json`, and persists all
artifacts safely to `/workspace/eval_artifacts/runs/`.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _bootstrap(eval_repo: Path) -> None:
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
    repo_str = str(eval_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


_MARKER = "__OFFEVAL__:"


def _precheck_kernel_src(k_src: str) -> str | None:
    if not k_src or not k_src.strip():
        return "Empty candidate code"
    if "@triton.jit" in k_src or "import triton" in k_src or "from triton" in k_src:
        return "Triton not supported in in-memory KernelBench eval"
    if "class ModelNew" not in k_src or "load_inline" not in k_src:
        return "Missing ModelNew or load_inline"
    try:
        ast.parse(k_src)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    return None


def _run_worker_json(payload_path: Path) -> int:
    cfg = json.loads(payload_path.read_text(encoding="utf-8"))
    eval_repo = Path(cfg["eval_repo"])
    _bootstrap(eval_repo)
    from src.utils import set_gpu_arch

    set_gpu_arch(["Ampere"])
    os.environ["TORCH_USE_CUDA_DSA"] = "1"
    if cfg.get("mode") == "compile_only":
        os.environ["MAX_JOBS"] = "2"
        if Path("/usr/lib/ccache").exists():
            os.environ["PATH"] = f"/usr/lib/ccache:{os.environ.get('PATH', '')}"
        import torch  # noqa: F401
        from src.eval import load_custom_model

        try:
            Path(cfg["build_dir"]).mkdir(parents=True, exist_ok=True)
            ctx: dict = {}
            cls = load_custom_model(cfg["k_src"], ctx, cfg["build_dir"])
            if cls is None:
                raise RuntimeError("ModelNew is None after load_custom_model")
            out_comp = {"compiled": True, "error": ""}
        except BaseException as exc:
            out_comp = {"compiled": False, "error": f"{type(exc).__name__}: {exc}"}
        print(_MARKER + json.dumps({"compile_only": out_comp}))
        return 0

    import torch
    from src.eval import (
        KernelExecResult,
        check_metadata_serializable_all_types,
        eval_kernel_against_ref,
        get_torch_dtype_from_string,
    )

    precision = cfg["precision"]
    if precision == "fp32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_float32_matmul_precision("highest")

    device = torch.device("cuda:0")
    dtype = get_torch_dtype_from_string(precision)
    sid = int(cfg["sid"])
    need_std = bool(cfg["need_std"])
    need_hid = bool(cfg["need_hid"])
    h_file = cfg.get("hidden_test_path")

    out_std = None
    out_hid = None

    if need_std:
        try:
            res = eval_kernel_against_ref(
                original_model_src=cfg["ref_src"],
                custom_model_src=cfg["k_src"],
                measure_performance=True,
                verbose=False,
                num_correct_trials=int(cfg["num_correct_trials"]),
                num_perf_trials=int(cfg["num_perf_trials"]),
                build_dir=cfg["build_dir"],
                device=device,
                precision=dtype,
                hidden_test_path=None,
            )
        except Exception as exc:
            res = KernelExecResult(compiled=False, correctness=False, metadata={"error": f"{type(exc).__name__}: {exc}"})
        if res is None:
            res = KernelExecResult(compiled=False, correctness=False, metadata={"error": "None result"})
        out_std = {
            "sample_id": sid,
            "compiled": bool(res.compiled),
            "correctness": bool(res.correctness),
            "metadata": check_metadata_serializable_all_types(res.metadata),
            "runtime": float(res.runtime),
            "runtime_stats": res.runtime_stats,
            "peak_memory": float(res.peak_memory),
            "memory_stats": res.memory_stats,
        }

    std_passed = out_std["correctness"] if out_std is not None else bool(cfg.get("std_passed", False))
    if std_passed and need_hid and h_file:
        try:
            h_res = eval_kernel_against_ref(
                original_model_src=cfg["ref_src"],
                custom_model_src=cfg["k_src"],
                measure_performance=False,
                verbose=False,
                num_correct_trials=int(cfg["num_correct_trials"]),
                num_perf_trials=1,
                build_dir=cfg["build_dir"],
                device=device,
                precision=dtype,
                hidden_test_path=h_file,
            )
        except Exception as exc:
            h_res = KernelExecResult(
                compiled=False, correctness=False, metadata={"hidden_runtime_error": f"{type(exc).__name__}: {exc}"}
            )
        if h_res is None:
            h_res = KernelExecResult(compiled=False, correctness=False, metadata={"hidden_runtime_error": "None"})
        out_hid = {
            "sample_id": sid,
            "compiled": bool(h_res.compiled),
            "correctness": bool(h_res.correctness),
            "metadata": check_metadata_serializable_all_types(h_res.metadata),
        }

    print(_MARKER + json.dumps({"std": out_std, "hid": out_hid}))
    return 0


def _run_proc_pg(cmd: list[str], env: dict[str, str] | None, timeout_s: int) -> tuple[int, str, str, bool]:
    """Run subprocess in its own process group and kill entire tree on timeout (no ninja pipe hang)."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode, out, err, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = "", ""
        return -1, out or "", err or "", True


def _compile_sample_subprocess(payload: dict, timeout_s: int = 180) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(payload, fh)
        tmp_p = Path(fh.name)
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = payload["build_dir"]
    env["TORCH_CUDA_ARCH_LIST"] = "Ampere"
    env["TORCH_USE_CUDA_DSA"] = "1"
    env["MAX_JOBS"] = "2"
    try:
        rc, out, err, timed_out = _run_proc_pg(
            [sys.executable, __file__, "--worker-json", str(tmp_p)],
            env=env,
            timeout_s=timeout_s,
        )
        if timed_out:
            return False, f"Compile timed out after {timeout_s}s | stderr={err[-300:]}"
        for line in reversed(out.splitlines()):
            if line.startswith(_MARKER):
                comp = json.loads(line[len(_MARKER) :]).get("compile_only", {})
                return bool(comp.get("compiled", False)), str(comp.get("error", ""))
        return False, (err or out or f"returncode={rc}")[-400:]
    finally:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass


def _eval_sample_subprocess(payload: dict, timeout_s: int = 120) -> tuple[dict | None, dict | None]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(payload, fh)
        tmp_p = Path(fh.name)
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = payload["build_dir"]
    env["TORCH_CUDA_ARCH_LIST"] = "Ampere"
    env["TORCH_USE_CUDA_DSA"] = "1"
    env["MAX_JOBS"] = "4"
    try:
        rc, out, err, timed_out = _run_proc_pg(
            [sys.executable, __file__, "--worker-json", str(tmp_p)],
            env=env,
            timeout_s=timeout_s,
        )
        if timed_out:
            std_err = {
                "sample_id": int(payload["sid"]),
                "compiled": False,
                "correctness": False,
                "metadata": {"error": f"Timed out after {timeout_s}s"},
                "runtime": -1.0,
                "runtime_stats": {},
                "peak_memory": -1.0,
                "memory_stats": {},
            } if payload["need_std"] else None
            return std_err, None
        for line in reversed(out.splitlines()):
            if line.startswith(_MARKER):
                data = json.loads(line[len(_MARKER) :])
                return data.get("std"), data.get("hid")
        err_tail = (err or out or f"returncode={rc}")[-500:]
        std_err = {
            "sample_id": int(payload["sid"]),
            "compiled": False,
            "correctness": False,
            "metadata": {"error": f"Worker crashed: {err_tail}"},
            "runtime": -1.0,
            "runtime_stats": {},
            "peak_memory": -1.0,
            "memory_stats": {},
        } if payload["need_std"] else None
        hid_err = {
            "sample_id": int(payload["sid"]),
            "compiled": False,
            "correctness": False,
            "metadata": {"hidden_runtime_error": f"Worker crashed: {err_tail}"},
        } if (payload["need_hid"] and payload.get("std_passed")) else None
        return std_err, hid_err
    finally:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass


def evaluate_run_official(
    *,
    eval_repo: Path,
    run_name: str,
    level: int,
    precision: str,
    num_samples: int,
    num_perf_trials: int = 50,
    num_correct_trials: int = 5,
    problem_start: int | None = None,
    problem_end: int | None = None,
    persist_root: Path = Path("/workspace/eval_artifacts"),
) -> dict:
    import torch

    _bootstrap(eval_repo)
    from src.dataset import construct_kernelbench_dataset
    from src.eval import (
        KernelExecResult,
        check_metadata_serializable_all_types,
        eval_kernel_against_ref,
        get_hidden_test_path,
        get_torch_dtype_from_string,
    )
    from src.utils import read_file, set_gpu_arch

    set_gpu_arch(["Ampere"])
    if precision == "fp32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.set_float32_matmul_precision("highest")

    run_dir = eval_repo / "runs" / run_name
    persist_run_dir = persist_root / "runs" / run_name
    persist_run_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Restore existing generated kernels / partial eval JSONs from /workspace/eval_artifacts/runs/
    for f in persist_run_dir.iterdir():
        dst = run_dir / f.name
        if not dst.exists() and f.is_file():
            shutil.copyfile(f, dst)

    std_path = run_dir / "eval_results.json"
    hid_path = run_dir / "eval_results_hidden.json"
    std_results = json.loads(std_path.read_text(encoding="utf-8")) if std_path.exists() else {}
    hid_results = json.loads(hid_path.read_text(encoding="utf-8")) if hid_path.exists() else {}

    dataset = construct_kernelbench_dataset(level)
    device = torch.device("cuda:0")
    dtype = get_torch_dtype_from_string(precision)

    # First ensure our locally measured A100 timing baselines exist inside eval_repo/results
    src_timing = Path("/workspace/results/timing")
    dst_timing = eval_repo / "results" / "timing"
    if src_timing.exists():
        shutil.copytree(src_timing, dst_timing, dirs_exist_ok=True, copy_function=shutil.copyfile)

    pending_compile: list[tuple[str, int, int, str, str, str, str]] = []
    pending_gpu: list[tuple[str, int, int, str, str, str, str, bool]] = []

    for p_path in dataset:
        pid = int(os.path.basename(p_path).split("_")[0])
        if problem_start is not None and pid < problem_start:
            continue
        if problem_end is not None and pid > problem_end:
            continue
        ref_src = read_file(p_path)

        for sid in range(num_samples):
            k_path = run_dir / f"level_{level}_problem_{pid}_sample_{sid}_kernel.py"
            if not k_path.exists():
                continue
            key = f"{pid}_{sid}"
            k_src = k_path.read_text(encoding="utf-8")
            prev_err = str((std_results.get(key, {}).get("metadata") or {}).get("error", ""))
            need_std = (key not in std_results) or prev_err.startswith(("Timed out after", "Compile timed out after"))
            need_hid = (key not in hid_results) and (need_std or std_results.get(key, {}).get("correctness", False))
            if not (need_std or need_hid):
                continue

            pre_err = _precheck_kernel_src(k_src) if need_std else None
            if pre_err is not None:
                std_results[key] = {
                    "sample_id": sid,
                    "compiled": False,
                    "correctness": False,
                    "metadata": {"error": pre_err},
                    "runtime": -1.0,
                    "runtime_stats": {},
                    "peak_memory": -1.0,
                    "memory_stats": {},
                }
                continue

            build_dir = str(eval_repo / "cache" / run_name / str(pid) / str(sid))
            h_file = str(get_hidden_test_path(level, pid))
            if need_std:
                pending_compile.append((key, pid, sid, ref_src, k_src, build_dir, h_file))
            elif need_hid:
                pending_gpu.append((key, pid, sid, ref_src, k_src, build_dir, h_file, False))

    if std_path.exists() or pending_compile:
        std_path.write_text(json.dumps(std_results), encoding="utf-8")

    if pending_compile:
        print(f"  [{run_name}] Stage 1 Parallel Compile ({len(pending_compile)} samples, 8 workers)...")

        def _do_comp(item):
            key, pid, sid, ref_src, k_src, build_dir, h_file = item
            ok, err = _compile_sample_subprocess(
                {
                    "mode": "compile_only",
                    "eval_repo": str(eval_repo),
                    "k_src": k_src,
                    "build_dir": build_dir,
                }
            )
            return item, ok, err

        comp_done = 0
        comp_ok = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for item, ok, err in pool.map(_do_comp, pending_compile):
                comp_done += 1
                key, pid, sid, ref_src, k_src, build_dir, h_file = item
                if ok:
                    comp_ok += 1
                    pending_gpu.append((key, pid, sid, ref_src, k_src, build_dir, h_file, True))
                else:
                    std_results[key] = {
                        "sample_id": sid,
                        "compiled": False,
                        "correctness": False,
                        "metadata": {"error": err[:600]},
                        "runtime": -1.0,
                        "runtime_stats": {},
                        "peak_memory": -1.0,
                        "memory_stats": {},
                    }
                if comp_done % 25 == 0 or comp_done == len(pending_compile):
                    std_path.write_text(json.dumps(std_results), encoding="utf-8")
                    shutil.copyfile(std_path, persist_run_dir / "eval_results.json")
                    print(f"  [{run_name}] Stage 1 Compile: {comp_done}/{len(pending_compile)} (compiled={comp_ok})")

    print(f"  [{run_name}] Stage 2 GPU Eval ({len(pending_gpu)} compiled/pending samples)...")
    for idx_g, (key, pid, sid, ref_src, k_src, build_dir, h_file, need_std) in enumerate(pending_gpu, start=1):
        out_std, out_hid = _eval_sample_subprocess(
            {
                "mode": "eval_full",
                "eval_repo": str(eval_repo),
                "precision": precision,
                "sid": sid,
                "ref_src": ref_src,
                "k_src": k_src,
                "build_dir": build_dir,
                "num_correct_trials": num_correct_trials,
                "num_perf_trials": num_perf_trials,
                "need_std": need_std,
                "need_hid": True,
                "std_passed": bool(std_results.get(key, {}).get("correctness", False)),
                "hidden_test_path": h_file,
            }
        )
        if out_std is not None:
            std_results[key] = out_std
            std_path.write_text(json.dumps(std_results), encoding="utf-8")
        if out_hid is not None:
            hid_results[key] = out_hid
            hid_path.write_text(json.dumps(hid_results), encoding="utf-8")

        if idx_g % 10 == 0 or idx_g == len(pending_gpu):
            shutil.copyfile(std_path, persist_run_dir / "eval_results.json")
            if hid_path.exists():
                shutil.copyfile(hid_path, persist_run_dir / "eval_results_hidden.json")
            print(f"  [{run_name}] Stage 2 GPU: {idx_g}/{len(pending_gpu)} evaluated")

    if std_path.exists():
        shutil.copyfile(std_path, persist_run_dir / "eval_results.json")
    if hid_path.exists():
        shutil.copyfile(hid_path, persist_run_dir / "eval_results_hidden.json")

    compiled_cnt = sum(1 for v in std_results.values() if v.get("compiled"))
    std_corr_cnt = sum(1 for v in std_results.values() if v.get("correctness"))
    hid_corr_cnt = sum(1 for v in hid_results.values() if v.get("correctness"))
    stats = {
        "run_name": run_name,
        "entries": len(std_results),
        "compiled": compiled_cnt,
        "std_correct": std_corr_cnt,
        "hidden_verified_correct": hid_corr_cnt,
    }
    print("[Official Eval]", json.dumps(stats))
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Official hidden-test + runtime evaluator")
    parser.add_argument("--worker-json", default="")
    parser.add_argument(
        "--eval-repo",
        default=os.environ.get("EVAL_REPO", "/workspace/src/eval/kernel_bench_verified"),
    )
    parser.add_argument("--run-name", default="")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--num-perf-trials", type=int, default=50)
    parser.add_argument("--problem-start", type=int, default=None)
    parser.add_argument("--problem-end", type=int, default=None)
    args = parser.parse_args()

    if args.worker_json:
        return _run_worker_json(Path(args.worker_json))
    if not args.run_name:
        parser.error("--run-name is required unless --worker-json is passed")

    evaluate_run_official(
        eval_repo=Path(args.eval_repo),
        run_name=args.run_name,
        level=args.level,
        precision=args.precision,
        num_samples=args.num_samples,
        num_perf_trials=args.num_perf_trials,
        problem_start=args.problem_start,
        problem_end=args.problem_end,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
