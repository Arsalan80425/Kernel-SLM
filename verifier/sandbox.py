"""
Isolated subprocess GPU compiler, multi-distribution (D1-D4 + neg + dynamic-shape) verifier,
and TF32/BF16 microsecond CUDA event benchmarker for RLVR rewards.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from verifier.anti_hack import check_candidate_ast

_MARKER = "__RESULT_JSON__:"

_WORKER_SCRIPT = r'''
import importlib.util
import json
import os
import statistics
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

import torch

MARKER = "__RESULT_JSON__:"


@contextmanager
def cache_lock(lock_path: Path):
    if fcntl is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def cast_inputs(inputs, target_dtype: torch.dtype):
    out = []
    for item in inputs:
        if torch.is_tensor(item):
            t = item.cuda()
            if t.is_floating_point():
                t = t.to(dtype=target_dtype)
            out.append(t)
        else:
            out.append(item)
    return out


def sync_params(ref_model, cand_model):
    ref_sd = ref_model.state_dict()
    cand_sd = cand_model.state_dict()
    shared = {k: v.clone() for k, v in ref_sd.items() if k in cand_sd and cand_sd[k].shape == v.shape}
    if shared:
        cand_model.load_state_dict(shared, strict=False)
        return

    ref_params = list(ref_model.parameters())
    cand_params = list(cand_model.parameters())
    if len(ref_params) == len(cand_params):
        with torch.no_grad():
            for rp, cp in zip(ref_params, cand_params):
                if rp.shape == cp.shape:
                    cp.copy_(rp)

    ref_bufs = [b for _, b in ref_model.named_buffers()]
    cand_bufs = [b for _, b in cand_model.named_buffers()]
    if len(ref_bufs) == len(cand_bufs):
        with torch.no_grad():
            for rb, cb in zip(ref_bufs, cand_bufs):
                if rb.shape == cb.shape:
                    cb.copy_(rb)


def call_get_inputs(mod, seed: int, dist_scale: float, dist_shift: float):
    try:
        return mod.get_inputs(seed=seed, dist_scale=dist_scale, dist_shift=dist_shift)
    except TypeError:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        raw = mod.get_inputs()
        scaled = []
        for t in raw:
            if torch.is_tensor(t) and t.is_floating_point():
                scaled.append(t * dist_scale + dist_shift)
            else:
                scaled.append(t)
        return scaled


def time_fn_ms(fn, inputs, warmup: int, trials: int, flush_buf: torch.Tensor) -> tuple[float, int]:
    torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*inputs)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    times = []
    with torch.no_grad():
        for _ in range(trials):
            flush_buf.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = fn(*inputs)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    peak_delta = max(0, torch.cuda.max_memory_allocated() - base_mem)
    return statistics.median(times), peak_delta


def main():
    work_dir = Path(sys.argv[1])
    warmup = int(sys.argv[2])
    trials = int(sys.argv[3])
    rtol = float(sys.argv[4])
    atol = float(sys.argv[5])
    precision = sys.argv[6]
    mode = sys.argv[7] if len(sys.argv) > 7 else "verify_full"
    lock_file = Path(sys.argv[8]) if len(sys.argv) > 8 and sys.argv[8] else None

    out = {
        "compiled": False,
        "correct": False,
        "speedup": 0.0,
        "baseline_ms": 0.0,
        "candidate_ms": 0.0,
        "memory_ratio": 1.0,
        "error": "",
        "details": {},
    }

    if mode == "compile_only":
        try:
            if lock_file is not None:
                with cache_lock(lock_file):
                    cand_mod = load_mod(work_dir / "cand.py", "cand_mod")
            else:
                cand_mod = load_mod(work_dir / "cand.py", "cand_mod")
            if not hasattr(cand_mod, "ModelNew"):
                raise AttributeError("ModelNew class missing from candidate module")
            out["compiled"] = True
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
        print(MARKER + json.dumps(out))
        return

    if not torch.cuda.is_available():
        out["error"] = "CUDA device unavailable inside worker"
        print(MARKER + json.dumps(out))
        return

    target_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    if precision == "fp32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    try:
        ref_mod = load_mod(work_dir / "ref.py", "ref_mod")
        dyn_mod = load_mod(work_dir / "dyn_ref.py", "dyn_mod") if (work_dir / "dyn_ref.py").exists() else None
        if lock_file is not None:
            with cache_lock(lock_file):
                cand_mod = load_mod(work_dir / "cand.py", "cand_mod")
        else:
            cand_mod = load_mod(work_dir / "cand.py", "cand_mod")

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        init_inputs = cast_inputs(ref_mod.get_init_inputs(), target_dtype)
        ref_model = ref_mod.Model(*init_inputs).to(device="cuda", dtype=target_dtype).eval()

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        cand_model = cand_mod.ModelNew(*init_inputs).to(device="cuda", dtype=target_dtype).eval()
        sync_params(ref_model, cand_model)
        out["compiled"] = True

        # Fast-fail D1_normal first (~20ms) before running D2-D4, dynamic-shape, and L2-flushed perf trials
        d1_inputs = cast_inputs(call_get_inputs(ref_mod, 0, 1.0, 0.0), target_dtype)
        distributions = [
            ("D1_normal", 0, 1.0, 0.0),
            ("D2_large", 1, 3.0, 0.0),
            ("D3_small", 2, 0.01, 0.0),
            ("D4_negated", 3, -1.0, 0.0),
            ("D4_shifted_neg", 4, 1.0, -1.0),
        ]
        for tag, seed, sc, sh in distributions:
            inps = d1_inputs if tag == "D1_normal" else cast_inputs(call_get_inputs(ref_mod, seed, sc, sh), target_dtype)
            with torch.no_grad():
                r_y = ref_model(*inps)
                c_y = cand_model(*inps)
            torch.cuda.synchronize()
            if r_y.shape != c_y.shape:
                raise AssertionError(f"{tag} shape mismatch: expected {tuple(r_y.shape)}, got {tuple(c_y.shape)}")
            if not torch.isfinite(c_y).all():
                raise AssertionError(f"{tag} produced NaN/Inf output")
            if precision == "bf16" and c_y.dtype != r_y.dtype:
                raise AssertionError(f"{tag} dtype mismatch: expected {r_y.dtype}, got {c_y.dtype}")
            eff_atol = min(atol, max(1e-4, atol * max(abs(sc), 0.1))) if precision == "fp32" else atol
            if not torch.allclose(c_y.float(), r_y.float(), rtol=rtol, atol=eff_atol):
                max_diff = (c_y.float() - r_y.float()).abs().max().item()
                raise AssertionError(f"{tag} numerical mismatch (max_abs_diff={max_diff:.6g}, rtol={rtol}, atol={eff_atol})")
            out["details"][tag] = "pass"

        # Perturbed dynamic-shape verification to defeat hardcoded grid/dim hacks
        if dyn_mod is not None:
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            dyn_init = cast_inputs(dyn_mod.get_init_inputs(), target_dtype)
            dyn_ref_model = dyn_mod.Model(*dyn_init).to(device="cuda", dtype=target_dtype).eval()
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            dyn_cand_model = cand_mod.ModelNew(*dyn_init).to(device="cuda", dtype=target_dtype).eval()
            sync_params(dyn_ref_model, dyn_cand_model)
            dyn_inps = cast_inputs(call_get_inputs(dyn_mod, 7, 1.0, 0.0), target_dtype)
            with torch.no_grad():
                dr_y = dyn_ref_model(*dyn_inps)
                dc_y = dyn_cand_model(*dyn_inps)
            torch.cuda.synchronize()
            if dr_y.shape != dc_y.shape:
                raise AssertionError(f"Dynamic-shape mismatch: expected {tuple(dr_y.shape)}, got {tuple(dc_y.shape)}")
            if precision == "bf16" and dc_y.dtype != dr_y.dtype:
                raise AssertionError(f"Dynamic-shape dtype mismatch: expected {dr_y.dtype}, got {dc_y.dtype}")
            if not torch.allclose(dc_y.float(), dr_y.float(), rtol=rtol, atol=atol):
                max_diff = (dc_y.float() - dr_y.float()).abs().max().item()
                raise AssertionError(f"Dynamic-shape numerical mismatch (max_abs_diff={max_diff:.6g})")
            out["details"]["dynamic_shape"] = "pass"

        out["correct"] = True

        # Microsecond benchmarking vs TF32/BF16 eager PyTorch baseline with L2 flush (~32 MiB)
        flush_buf = torch.empty((8 * 1024 * 1024,), dtype=torch.float32, device="cuda")
        ref_ms, ref_mem = time_fn_ms(ref_model, d1_inputs, warmup=warmup, trials=trials, flush_buf=flush_buf)
        cand_ms, cand_mem = time_fn_ms(cand_model, d1_inputs, warmup=warmup, trials=trials, flush_buf=flush_buf)

        out["baseline_ms"] = round(ref_ms, 5)
        out["candidate_ms"] = round(cand_ms, 5)
        out["speedup"] = round(ref_ms / max(cand_ms, 1e-6), 4)
        out["memory_ratio"] = round((cand_mem + 1) / max(ref_mem + 1, 1), 4)

    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"

    print(MARKER + json.dumps(out))


if __name__ == "__main__":
    main()
'''


@dataclass
class VerificationResult:
    ast_ok: bool
    compiled: bool = False
    correct: bool = False
    speedup: float = 0.0
    baseline_ms: float = 0.0
    candidate_ms: float = 0.0
    memory_ratio: float = 1.0
    reward: float = 0.0
    error: str = ""
    details: dict = field(default_factory=dict)


def compute_grpo_reward(res: VerificationResult) -> float:
    """Anti-lazy continuous shaped RLVR reward rewarding AST -> compile -> D1-D4 -> >1.0x speedup & low VRAM."""
    if not res.ast_ok:
        return 0.0
    if not res.compiled:
        return 0.10
    if not res.correct:
        return 0.30

    sp = max(0.0, float(res.speedup))
    if sp < 0.85:
        score = 0.60 + 0.40 * (sp / 0.85)
    elif sp < 1.0:
        score = 1.00 + 0.50 * ((sp - 0.85) / 0.15)
    else:
        score = 1.50 + min(2.50, 1.2 * math.log2(sp) + 0.5 * (sp - 1.0))
        if sp >= 1.05:
            score += 0.25

    if 0.0 < res.memory_ratio <= 0.90:
        score += 0.20
    elif res.memory_ratio > 1.30:
        score -= 0.15

    return round(score, 4)


_SO_CACHE_ROOT = Path("/tmp/kslm_so_cache")


def _extract_const_assigns(tree: ast.Module) -> dict[str, object]:
    consts: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    return consts


def _eval_with_consts(node: ast.AST | None, consts: dict[str, object]) -> object | None:
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def static_cuda_precheck(candidate_code: str) -> str | None:
    """<1ms static pre-nvcc validation rejecting Triton, `sources=`, and mismatched C++ signatures."""
    if not candidate_code or not candidate_code.strip():
        return "Empty candidate code."
    if "@triton.jit" in candidate_code or re.search(r"\bimport\s+triton\b|\bfrom\s+triton\b", candidate_code):
        return "Candidate must use CUDA C++ load_inline (Triton @jit cannot exec in-memory)."
    if "load_inline" not in candidate_code:
        return "Candidate must compile custom CUDA C++ via torch.utils.cpp_extension.load_inline."

    try:
        tree = ast.parse(candidate_code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    consts = _extract_const_assigns(tree)
    load_calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Name) and fn.id == "load_inline") or (
                isinstance(fn, ast.Attribute) and fn.attr == "load_inline"
            ):
                load_calls.append(node)

    if not load_calls:
        return "No load_inline(...) call found."

    for call in load_calls:
        kw = {k.arg: k.value for k in call.keywords if k.arg is not None}
        if "sources" in kw:
            return "load_inline() got unexpected keyword argument 'sources' (use cpp_sources & cuda_sources)."
        if "cuda_sources" not in kw:
            return "load_inline() missing required 'cuda_sources' keyword argument."
        cpp_val = _eval_with_consts(kw.get("cpp_sources"), consts)
        cuda_val = _eval_with_consts(kw.get("cuda_sources"), consts)
        funcs_val = _eval_with_consts(kw.get("functions"), consts)
        if isinstance(funcs_val, (list, tuple)) and isinstance(cuda_val, str):
            for fn_name in funcs_val:
                if isinstance(fn_name, str) and fn_name:
                    if not re.search(rf"\b{re.escape(fn_name)}\b", cuda_val):
                        return f"load_inline functions=['{fn_name}'] not implemented in cuda_sources."
                    if isinstance(cpp_val, str) and not re.search(rf"\b{re.escape(fn_name)}\b", cpp_val):
                        return f"load_inline functions=['{fn_name}'] missing declaration in cpp_sources."
    return None


def _compute_cuda_cache_key(candidate_code: str) -> str:
    """Content-addressed hash over CUDA/CPP extension sources + CUDA arch/flags."""
    payload = candidate_code
    try:
        tree = ast.parse(candidate_code)
        consts = _extract_const_assigns(tree)
        parts: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if (isinstance(fn, ast.Name) and fn.id == "load_inline") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "load_inline"
                ):
                    for k in sorted((k for k in node.keywords if k.arg), key=lambda x: x.arg or ""):
                        if k.arg in {"cpp_sources", "cuda_sources", "functions", "extra_cuda_cflags", "extra_cflags"}:
                            val = _eval_with_consts(k.value, consts)
                            parts.append(f"{k.arg}={val!r}" if val is not None else ast.dump(k.value))
        if parts:
            payload = "\n".join(parts)
    except Exception:
        pass
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "8.0")
    raw = f"{arch}\n{payload}".encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:24]


def _worker_env(ext_cache: Path, max_jobs: str = "4") -> dict[str, str]:
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = str(ext_cache)
    env["CUDA_LAUNCH_BLOCKING"] = "0"
    env.setdefault("MAX_JOBS", max_jobs)
    if Path("/usr/lib/ccache").exists() and "/usr/lib/ccache" not in env.get("PATH", ""):
        env["PATH"] = f"/usr/lib/ccache:{env.get('PATH', '')}"
    return env


def _run_worker(
    *,
    reference_code: str,
    candidate_code: str,
    dynamic_shape_code: str,
    precision: str,
    warmup: int,
    trials: int,
    eff_rtol: float,
    eff_atol: float,
    timeout_s: int,
    mode: str,
    cache_key: str,
    max_jobs: str = "4",
) -> VerificationResult:
    ext_cache = _SO_CACHE_ROOT / cache_key
    ext_cache.mkdir(parents=True, exist_ok=True)
    lock_file = _SO_CACHE_ROOT / f"{cache_key}.lock"

    with tempfile.TemporaryDirectory(prefix="kslm_ver_") as tmp:
        work_dir = Path(tmp)
        (work_dir / "ref.py").write_text(reference_code, encoding="utf-8")
        if dynamic_shape_code:
            (work_dir / "dyn_ref.py").write_text(dynamic_shape_code, encoding="utf-8")
        (work_dir / "cand.py").write_text(candidate_code, encoding="utf-8")
        worker_path = work_dir / "_worker.py"
        worker_path.write_text(_WORKER_SCRIPT, encoding="utf-8")

        env = _worker_env(ext_cache, max_jobs=max_jobs)
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(worker_path),
                    str(work_dir),
                    str(warmup),
                    str(trials),
                    str(eff_rtol),
                    str(eff_atol),
                    precision,
                    mode,
                    str(lock_file),
                ],
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            res = VerificationResult(ast_ok=True, error=f"Kernel {mode} timed out after {timeout_s}s")
            res.reward = compute_grpo_reward(res)
            return res

        payload = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(_MARKER):
                payload = json.loads(line[len(_MARKER) :])
                break

        if payload is None:
            err_tail = (proc.stderr or proc.stdout or f"Process exited {proc.returncode}")[-1200:]
            res = VerificationResult(ast_ok=True, error=f"Subprocess crashed ({proc.returncode}): {err_tail}")
            res.reward = compute_grpo_reward(res)
            return res

        res = VerificationResult(
            ast_ok=True,
            compiled=bool(payload.get("compiled", False)),
            correct=bool(payload.get("correct", False)),
            speedup=float(payload.get("speedup", 0.0)),
            baseline_ms=float(payload.get("baseline_ms", 0.0)),
            candidate_ms=float(payload.get("candidate_ms", 0.0)),
            memory_ratio=float(payload.get("memory_ratio", 1.0)),
            error=str(payload.get("error", "")),
            details=dict(payload.get("details", {})),
        )
        res.reward = compute_grpo_reward(res)
        return res


def verify_candidate_subprocess(
    *,
    reference_code: str,
    candidate_code: str,
    dynamic_shape_code: str = "",
    precision: str = "fp32",
    warmup: int = 8,
    trials: int = 25,
    rtol: float | None = None,
    atol: float | None = None,
    timeout_s: int = 90,
    require_cuda_inline: bool = False,
) -> VerificationResult:
    """Safely verify & benchmark a candidate kernel inside an isolated child process with .so cache."""
    if require_cuda_inline:
        pre_err = static_cuda_precheck(candidate_code)
        if pre_err:
            res = VerificationResult(ast_ok=False, error=pre_err)
            res.reward = compute_grpo_reward(res)
            return res
    ast_report = check_candidate_ast(candidate_code)
    if not ast_report.ok:
        res = VerificationResult(ast_ok=False, error="; ".join(ast_report.violations))
        res.reward = compute_grpo_reward(res)
        return res

    tol_default = 1e-2 if precision in {"bf16", "fp16"} else 1e-3
    eff_rtol = tol_default if rtol is None else rtol
    eff_atol = tol_default if atol is None else atol
    cache_key = _compute_cuda_cache_key(candidate_code)
    return _run_worker(
        reference_code=reference_code,
        candidate_code=candidate_code,
        dynamic_shape_code=dynamic_shape_code,
        precision=precision,
        warmup=warmup,
        trials=trials,
        eff_rtol=eff_rtol,
        eff_atol=eff_atol,
        timeout_s=timeout_s,
        mode="verify_full",
        cache_key=cache_key,
        max_jobs="4",
    )


def verify_candidates_batch(
    items: list[dict],
    *,
    compile_workers: int = 12,
    gpu_workers: int = 4,
    warmup: int = 4,
    trials: int = 12,
    timeout_s: int = 85,
    require_cuda_inline: bool = True,
) -> list[VerificationResult]:
    """
    Two-stage split batch verifier:
      0) <1ms pre-nvcc AST + load_inline signature filter
      1) Deduplicated parallel CPU compilation (`compile_workers=12`, `MAX_JOBS=2`) into `/tmp/kslm_so_cache`
      2) Parallel GPU D1-fast-fail -> D1-D4 + dynamic-shape + L2-flushed profiling (`gpu_workers=4`)
    Each item dict requires `reference_code`, `candidate_code`, optional `dynamic_shape_code`, `precision`.
    """
    n = len(items)
    if n == 0:
        return []

    results: list[VerificationResult | None] = [None] * n
    compile_pending: dict[str, tuple[int, dict]] = {}
    item_keys: dict[int, str] = {}

    for idx, it in enumerate(items):
        cand = it["candidate_code"]
        if require_cuda_inline:
            pre_err = static_cuda_precheck(cand)
            if pre_err:
                r = VerificationResult(ast_ok=False, error=pre_err)
                r.reward = compute_grpo_reward(r)
                results[idx] = r
                continue
        ast_rep = check_candidate_ast(cand)
        if not ast_rep.ok:
            r = VerificationResult(ast_ok=False, error="; ".join(ast_rep.violations))
            r.reward = compute_grpo_reward(r)
            results[idx] = r
            continue

        ck = _compute_cuda_cache_key(cand)
        item_keys[idx] = ck
        if ck not in compile_pending:
            compile_pending[ck] = (idx, it)

    compile_status: dict[str, VerificationResult] = {}
    if compile_pending:
        def _compile_one(entry: tuple[str, tuple[int, dict]]) -> tuple[str, VerificationResult]:
            ck, (_idx, it) = entry
            prec = it.get("precision", "fp32")
            res = _run_worker(
                reference_code=it["reference_code"],
                candidate_code=it["candidate_code"],
                dynamic_shape_code="",
                precision=prec,
                warmup=1,
                trials=1,
                eff_rtol=1e-3,
                eff_atol=1e-3,
                timeout_s=timeout_s,
                mode="compile_only",
                cache_key=ck,
                max_jobs="2",
            )
            return ck, res

        comp_done = 0
        comp_ok = 0
        with ThreadPoolExecutor(max_workers=max(1, min(compile_workers, len(compile_pending)))) as cpool:
            for ck, res in cpool.map(_compile_one, list(compile_pending.items())):
                compile_status[ck] = res
                comp_done += 1
                comp_ok += int(res.compiled)
                if len(compile_pending) >= 20 and (comp_done % 50 == 0 or comp_done == len(compile_pending)):
                    print(f"  [BatchVerify Stage 1 Compile] {comp_done}/{len(compile_pending)} (compiled={comp_ok})")

    gpu_indices: list[int] = []
    for idx, ck in item_keys.items():
        cres = compile_status[ck]
        if not cres.compiled:
            results[idx] = cres
        else:
            gpu_indices.append(idx)

    if gpu_indices:
        def _gpu_one(idx: int) -> tuple[int, VerificationResult]:
            it = items[idx]
            prec = it.get("precision", "fp32")
            tol = 1e-2 if prec in {"bf16", "fp16"} else 1e-3
            res = _run_worker(
                reference_code=it["reference_code"],
                candidate_code=it["candidate_code"],
                dynamic_shape_code=it.get("dynamic_shape_code", ""),
                precision=prec,
                warmup=warmup,
                trials=trials,
                eff_rtol=tol,
                eff_atol=tol,
                timeout_s=timeout_s,
                mode="verify_full",
                cache_key=item_keys[idx],
                max_jobs="2",
            )
            return idx, res

        gpu_done = 0
        gpu_corr = 0
        with ThreadPoolExecutor(max_workers=max(1, min(gpu_workers, len(gpu_indices)))) as gpool:
            for idx, res in gpool.map(_gpu_one, gpu_indices):
                results[idx] = res
                gpu_done += 1
                gpu_corr += int(res.correct)
                if len(gpu_indices) >= 20 and (gpu_done % 50 == 0 or gpu_done == len(gpu_indices)):
                    print(f"  [BatchVerify Stage 2 GPU] {gpu_done}/{len(gpu_indices)} (correct={gpu_corr})")

    return [r if r is not None else VerificationResult(ast_ok=False, error="Unprocessed") for r in results]
