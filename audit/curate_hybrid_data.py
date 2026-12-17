"""
Curate, decontaminate, and GPU-verify the Zero-Leakage Hybrid Dataset:
  - 23-family procedural PyTorch tasks (`synth_train.jsonl`, `synth_val.jsonl`)
  - Real GitHub PyTorch modules from `GPUMODE/KernelBook` (normalized & deduplicated)
  - Real `cudaLLM-data` SFT trajectories (`sft_cuda_llm_r1.parquet`) + RL prompts (`rl_cuda_llm_0424.parquet`)

Isolated in `audit/` (NEVER imported by `synth/`, `verifier/`, or `train/`), reading held-out
`KernelBench` strictly as a read-only blacklist to prove 0% AST isomorphism & <0.30 8-gram overlap.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from audit.decontaminate import BlacklistIndex, audit_jsonl_dataset, build_eval_blacklist, check_against_blacklist
from synth.generator import generate_dataset
from verifier.anti_hack import check_candidate_ast
from verifier.prompting import build_kernel_prompt, condense_thinking_trace, extract_python_code
from verifier.sandbox import verify_candidate_subprocess, verify_candidates_batch

_MODEL_BLOCK_RE = re.compile(
    r"Now you are given the below PyTorch model:\s*```(?:python)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


def extract_cudallm_sft_pair(prompt_text: str, response_text: str) -> tuple[str, str, str] | None:
    """Return `(ref_code, thinking_text, cand_code)` from a cudaLLM SFT row, or None."""
    m = _MODEL_BLOCK_RE.search(prompt_text or "")
    if not m:
        return None
    ref_code = m.group(1).strip()
    if "class Model" not in ref_code or "def get_inputs" not in ref_code:
        return None

    cand_code = extract_python_code(response_text or "")
    if not cand_code or "class ModelNew" not in cand_code:
        return None

    # Reasoning precedes final fenced block
    idx = (response_text or "").rfind("```")
    # Find opening fence of final code block
    m_all = list(re.finditer(r"```(?:python|py)?\s*\n.*?```", response_text or "", re.DOTALL | re.IGNORECASE))
    raw_think = response_text[: m_all[-1].start()].strip() if m_all else ""
    raw_think = re.sub(r"</?think>", "", raw_think).strip()
    thinking = condense_thinking_trace(raw_think, max_chars=1600)
    del idx
    return ref_code, thinking, cand_code


def normalize_kernelbook_py(py_code: str, entry_point: str) -> str | None:
    """Normalize a KernelBook `python_code` module to standard `Model` + `get_init_inputs() -> list`."""
    if not py_code or not entry_point:
        return None
    try:
        tree = ast.parse(py_code)
    except SyntaxError:
        return None

    found_cls = False
    has_get_inputs = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == entry_point:
            node.name = "Model"
            found_cls = True
        elif isinstance(node, ast.FunctionDef) and node.name == "get_inputs":
            has_get_inputs = True
    if not found_cls or not has_get_inputs:
        return None

    normalized = ast.unparse(tree)
    normalized = re.sub(rf"\b{re.escape(entry_point)}\b", "Model", normalized)

    # Fast, safe AST normalization for KernelBook `get_init_inputs()` returning `[args_list, kwargs_dict]`
    init_fn_node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_init_inputs"),
        None,
    )
    if init_fn_node is not None and init_fn_node.body:
        ret_stmt = init_fn_node.body[-1]
        if isinstance(ret_stmt, ast.Return) and ret_stmt.value is not None:
            try:
                init_val = ast.literal_eval(ret_stmt.value)
            except Exception:
                init_val = None
            if (
                isinstance(init_val, (list, tuple))
                and len(init_val) == 2
                and isinstance(init_val[0], list)
                and isinstance(init_val[1], dict)
            ):
                pos_args, kw_dict = init_val[0], init_val[1]
                if len(kw_dict) == 0:
                    normalized += f"\ndef get_init_inputs():\n    return {pos_args!r}\n"
                    return normalized
                elif len(pos_args) == 0:
                    model_def = next(
                        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"), None
                    )
                    m_init = next(
                        (f for f in model_def.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None
                    ) if model_def else None
                    if m_init is not None:
                        p_names = [a.arg for a in m_init.args.args if a.arg != "self"]
                        if len(p_names) >= len(kw_dict) and set(kw_dict.keys()).issubset(set(p_names)):
                            try:
                                ordered = [kw_dict[p] for p in p_names[: len(kw_dict)]]
                                normalized += f"\ndef get_init_inputs():\n    return {ordered!r}\n"
                                return normalized
                            except KeyError:
                                return None
                return None
    return normalized


def normalize_kernelbook_triton(triton_code: str, entry_point: str) -> str | None:
    """Accept ONLY standalone Triton kernels free of `torch._inductor` / `_dynamo` hacks."""
    if not triton_code or "_inductor" in triton_code or "torch._C" in triton_code or "extern_kernels" in triton_code:
        return None
    cand = re.sub(rf"\bclass\s+{re.escape(entry_point)}New\b", "class ModelNew", triton_code)
    if "class ModelNew" not in cand:
        return None
    return cand


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate, decontaminate, and verify hybrid dataset")
    parser.add_argument(
        "--eval-kb-dir",
        default=os.path.join(
            os.environ.get("EVAL_REPO", "/workspace/src/eval/kernel_bench_verified"), "KernelBench"
        ),
    )
    parser.add_argument("--ext-dir", default="/workspace/data/external")
    parser.add_argument("--output-dir", default="/workspace/data/curated")
    parser.add_argument("--report", default="/workspace/audit/leakage_audit_report.json")
    parser.add_argument("--synth-train", type=int, default=5200)
    parser.add_argument("--synth-val", type=int, default=400)
    parser.add_argument("--max-cuda-sft-attempts", type=int, default=220)
    parser.add_argument("--max-cuda-sft-verify", type=int, default=180)
    parser.add_argument("--max-kb-triton-attempts", type=int, default=40)
    parser.add_argument("--max-kb-triton-verify", type=int, default=30)
    parser.add_argument("--max-real-prompts", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compile-workers", type=int, default=12)
    parser.add_argument("--min-cuda-speedup", type=float, default=0.85)
    parser.add_argument("--append-cuda-sft", action="store_true", help="Keep existing sft_real_verified.jsonl rows and mine additional verified pairs")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blacklist: BlacklistIndex = build_eval_blacklist(Path(args.eval_kb_dir))
    print(f"[Audit] Blacklist indexed {blacklist.eval_file_count} held-out files.")

    audit_datasets: list[dict] = []

    # 1. Generate & strictly decontaminate 23-family procedural synthetic tasks (reuse if already present)
    st_path = out_dir / "synth_train.jsonl"
    sv_path = out_dir / "synth_val.jsonl"
    if st_path.exists() and st_path.stat().st_size > 0 and sv_path.exists() and sv_path.stat().st_size > 0:
        tr_cnt = sum(1 for _ in st_path.open("r", encoding="utf-8"))
        va_cnt = sum(1 for _ in sv_path.open("r", encoding="utf-8"))
        audit_datasets.extend([
            {"input": str(st_path), "kept": tr_cnt, "reused": True},
            {"input": str(sv_path), "kept": va_cnt, "reused": True},
        ])
        print(f"[Audit] Reusing existing clean synth splits: {tr_cnt} train, {va_cnt} val")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            raw_tr, raw_va = generate_dataset(
                num_train=args.synth_train, num_val=args.synth_val, seed=20261215, output_dir=tmp
            )
            rep_tr = audit_jsonl_dataset(
                input_jsonl=raw_tr, clean_output_jsonl=st_path, blacklist=blacklist
            )
            rep_va = audit_jsonl_dataset(
                input_jsonl=raw_va, clean_output_jsonl=sv_path, blacklist=blacklist
            )
            audit_datasets.extend([rep_tr, rep_va])
            print("[Audit] Synth clean:", rep_tr["kept"], "train,", rep_va["kept"], "val")

    import pyarrow.parquet as pq

    seen_ref_hashes: set[str] = set()
    verified_sft_rows: list[dict] = []
    real_prompt_rows: list[dict] = []

    # Track stats cleanly
    ext_stats: dict[str, dict] = {
        "cudaLLM_sft": {"scanned": 0, "decontam_clean": 0, "ast_ok": 0, "gpu_attempted": 0, "gpu_verified_fast": 0, "rejected": 0},
        "cudaLLM_rl": {"scanned": 0, "decontam_clean": 0, "rejected": 0},
        "KernelBook": {"scanned": 0, "decontam_clean": 0, "non_inductor_triton": 0, "gpu_attempted": 0, "gpu_verified_fast": 0, "rejected": 0},
    }

    real_sft_path = out_dir / "sft_real_verified.jsonl"
    existing_sft_hashes: set[str] = set()
    if args.append_cuda_sft and real_sft_path.exists() and real_sft_path.stat().st_size > 0:
        for line in real_sft_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row_ex = json.loads(line)
            # Re-condense existing concise <think> traces cleanly
            msgs_ex = row_ex.get("messages", [])
            if len(msgs_ex) >= 3:
                u_msg = msgs_ex[1].get("content", "")
                existing_sft_hashes.add(hashlib.sha256(u_msg.encode("utf-8")).hexdigest()[:16])
                a_msg = msgs_ex[-1].get("content", "")
                c_code = extract_python_code(a_msg)
                m_b = list(re.finditer(r"```(?:python|py)?\s*\n.*?```", a_msg, re.DOTALL | re.IGNORECASE))
                raw_t = re.sub(r"</?think>", "", a_msg[: m_b[-1].start()] if m_b else "").strip()
                cond_t = condense_thinking_trace(raw_t, max_chars=1600)
                if c_code:
                    msgs_ex[-1]["content"] = (
                        f"<think>\n{cond_t}\n</think>\n\n```python\n{c_code}\n```" if cond_t else f"```python\n{c_code}\n```"
                    )
            if row_ex.get("ref_sha256"):
                existing_sft_hashes.add(row_ex["ref_sha256"])
            verified_sft_rows.append(row_ex)
        print(f"[Curate] Preloaded {len(verified_sft_rows)} existing verified rows for --append-cuda-sft.")

    ext_root = Path(args.ext_dir)
    sft_pq = ext_root / "ByteDance-Seed__cudaLLM-data" / "sft_cuda_llm_r1.parquet"
    if sft_pq.exists():
        pf = pq.ParquetFile(str(sft_pq))
        print(f"[Curate] Scanning {pf.metadata.num_rows} rows from cudaLLM SFT parquet...")
        sft_gpu_queue: list[tuple[str, str, str, str]] = []
        seen_queue_hashes: set[str] = set()
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg).to_pylist():
                ext_stats["cudaLLM_sft"]["scanned"] += 1
                parsed = extract_cudallm_sft_pair(row.get("prompts", ""), row.get("responses", ""))
                if not parsed:
                    ext_stats["cudaLLM_sft"]["rejected"] += 1
                    continue
                ref_code, thinking, cand_code = parsed
                ok_bl, _, _ = check_against_blacklist(ref_code, blacklist)
                if not ok_bl:
                    ext_stats["cudaLLM_sft"]["rejected"] += 1
                    continue
                ext_stats["cudaLLM_sft"]["decontam_clean"] += 1

                h = hashlib.sha256(ref_code.encode("utf-8")).hexdigest()[:16]
                if h not in seen_ref_hashes and len(real_prompt_rows) < int(args.max_real_prompts * 0.35):
                    seen_ref_hashes.add(h)
                    real_prompt_rows.append(
                        {
                            "task_id": f"ext_real_{len(real_prompt_rows):05d}",
                            "family": "external_cudallm_sft_prompt",
                            "difficulty": 2,
                            "precision": "fp32",
                            "reference_code": ref_code,
                            "dynamic_shape_code": "",
                            "code_sha256": h,
                        }
                    )

                prompt_sig = hashlib.sha256(build_kernel_prompt(ref_code, precision="fp32")[1]["content"].encode("utf-8")).hexdigest()[:16]
                if h in existing_sft_hashes or prompt_sig in existing_sft_hashes or h in seen_queue_hashes:
                    continue
                rep_ast = check_candidate_ast(cand_code)
                if rep_ast.ok and len(sft_gpu_queue) < args.max_cuda_sft_attempts:
                    seen_queue_hashes.add(h)
                    ext_stats["cudaLLM_sft"]["ast_ok"] += 1
                    sft_gpu_queue.append((h, ref_code, thinking, cand_code))
                if len(sft_gpu_queue) >= args.max_cuda_sft_attempts and len(real_prompt_rows) >= int(args.max_real_prompts * 0.35):
                    break
            if len(sft_gpu_queue) >= args.max_cuda_sft_attempts and len(real_prompt_rows) >= int(args.max_real_prompts * 0.35):
                break

        print(
            f"[Curate] Verifying {len(sft_gpu_queue)} clean cudaLLM SFT candidates "
            f"(compile_workers={args.compile_workers}, gpu_workers={args.workers})..."
        )
        batch_items = [
            {"reference_code": r_c, "candidate_code": ca_c, "precision": "fp32"}
            for (_h, r_c, _th, ca_c) in sft_gpu_queue
        ]
        batch_res = verify_candidates_batch(
            batch_items,
            compile_workers=args.compile_workers,
            gpu_workers=args.workers,
            warmup=3,
            trials=8,
            timeout_s=90,
            require_cuda_inline=True,
        )
        for idx_s, ((h, ref_code, thinking, cand_code), res) in enumerate(zip(sft_gpu_queue, batch_res), start=1):
            ext_stats["cudaLLM_sft"]["gpu_attempted"] += 1
            if idx_s <= 5:
                print(
                    f"  [Curate][cudaLLM sample {idx_s}] "
                    f"compiled={res.compiled} correct={res.correct} speedup={res.speedup:.3f} "
                    f"err={(res.error or '')[:140]}"
                )
            if (
                res.correct
                and res.speedup >= args.min_cuda_speedup
                and ext_stats["cudaLLM_sft"]["gpu_verified_fast"] < args.max_cuda_sft_verify
            ):
                ext_stats["cudaLLM_sft"]["gpu_verified_fast"] += 1
                assistant_msg = (
                    f"<think>\n{thinking}\n</think>\n\n```python\n{cand_code}\n```"
                    if thinking
                    else f"```python\n{cand_code}\n```"
                )
                verified_sft_rows.append(
                    {
                        "task_id": f"ext_cudallm_sft_{len(verified_sft_rows) + 1:05d}",
                        "ref_sha256": h,
                        "family": "external_cudallm_cuda",
                        "precision": "fp32",
                        "trajectory_type": "real_verified_sft",
                        "speedup": res.speedup,
                        "messages": [
                            *build_kernel_prompt(ref_code, precision="fp32"),
                            {"role": "assistant", "content": assistant_msg},
                        ],
                    }
                )
            if ext_stats["cudaLLM_sft"]["gpu_attempted"] % 50 == 0:
                print(f"  [Curate] cudaLLM_sft progress: {ext_stats['cudaLLM_sft']}")
        print("[Curate] cudaLLM_sft stats:", ext_stats["cudaLLM_sft"])

    # 2. Curate KernelBook GitHub tasks
    kb_pq = ext_root / "GPUMODE__KernelBook" / "dataset_permissive.parquet"
    if kb_pq.exists():
        pf = pq.ParquetFile(str(kb_pq))
        print(f"[Curate] Scanning {pf.metadata.num_rows} rows from GPUMODE/KernelBook...")
        for rg in range(pf.num_row_groups):
            for row in pf.read_row_group(rg).to_pylist():
                ext_stats["KernelBook"]["scanned"] += 1
                ep = row.get("entry_point", "")
                norm_py = normalize_kernelbook_py(row.get("python_code", ""), ep)
                if not norm_py:
                    ext_stats["KernelBook"]["rejected"] += 1
                    continue
                ok_bl, _, _ = check_against_blacklist(norm_py, blacklist)
                if not ok_bl:
                    ext_stats["KernelBook"]["rejected"] += 1
                    continue
                ext_stats["KernelBook"]["decontam_clean"] += 1

                # Re-verify standalone non-inductor Triton candidates if present
                cand_triton = normalize_kernelbook_triton(row.get("triton_code", ""), ep)
                if cand_triton and check_candidate_ast(cand_triton).ok:
                    ext_stats["KernelBook"]["non_inductor_triton"] += 1
                    if (
                        ext_stats["KernelBook"]["gpu_attempted"] < args.max_kb_triton_attempts
                        and ext_stats["KernelBook"]["gpu_verified_fast"] < args.max_kb_triton_verify
                    ):
                        ext_stats["KernelBook"]["gpu_attempted"] += 1
                        res = verify_candidate_subprocess(
                            reference_code=norm_py,
                            candidate_code=cand_triton,
                            precision="fp32",
                            warmup=3,
                            trials=8,
                            rtol=1e-3,
                            atol=1e-3,
                            timeout_s=40,
                        )
                        if ext_stats["KernelBook"]["gpu_attempted"] <= 5:
                            print(
                                f"  [Curate][KernelBook sample {ext_stats['KernelBook']['gpu_attempted']}] "
                                f"compiled={res.compiled} correct={res.correct} speedup={res.speedup:.3f} "
                                f"err={(res.error or '')[:140]}"
                            )
                        if ext_stats["KernelBook"]["gpu_attempted"] % 25 == 0:
                            print(f"  [Curate] KernelBook progress: {ext_stats['KernelBook']}")
                        if res.correct and res.speedup >= 0.90:
                            ext_stats["KernelBook"]["gpu_verified_fast"] += 1
                            verified_sft_rows.append(
                                {
                                    "task_id": f"ext_kb_sft_{ext_stats['KernelBook']['gpu_verified_fast']:05d}",
                                    "family": "external_kernelbook_triton",
                                    "precision": "fp32",
                                    "trajectory_type": "real_verified_sft",
                                    "speedup": res.speedup,
                                    "messages": [
                                        *build_kernel_prompt(norm_py, precision="fp32"),
                                        {"role": "assistant", "content": f"```python\n{cand_triton}\n```"},
                                    ],
                                }
                            )

                h = hashlib.sha256(norm_py.encode("utf-8")).hexdigest()[:16]
                if h not in seen_ref_hashes and len(real_prompt_rows) < int(args.max_real_prompts * 0.65):
                    seen_ref_hashes.add(h)
                    prec = "bf16" if (len(real_prompt_rows) % 4 == 0) else "fp32"
                    real_prompt_rows.append(
                        {
                            "task_id": f"ext_kb_{len(real_prompt_rows):05d}",
                            "family": "external_kernelbook",
                            "difficulty": 2,
                            "precision": prec,
                            "reference_code": norm_py,
                            "dynamic_shape_code": "",
                            "code_sha256": h,
                        }
                    )
        print("[Curate] KernelBook stats:", ext_stats["KernelBook"])

    # 3. Curate diverse multi-op RL tasks from cudaLLM RL parquet (`rl_cuda_llm_0424.parquet`)
    rl_pq = ext_root / "ByteDance-Seed__cudaLLM-data" / "rl_cuda_llm_0424.parquet"
    if rl_pq.exists():
        pf = pq.ParquetFile(str(rl_pq))
        print(f"[Curate] Scanning diverse RL prompts from {pf.metadata.num_rows} cudaLLM RL rows...")
        seen_ops_counts: dict[str, int] = {}
        for rg in range(pf.num_row_groups):
            if len(real_prompt_rows) >= args.max_real_prompts:
                break
            for row in pf.read_row_group(rg).to_pylist():
                if len(real_prompt_rows) >= args.max_real_prompts:
                    break
                ext_stats["cudaLLM_rl"]["scanned"] += 1
                py_code = (row.get("py_code") or "").strip()
                if not py_code or "class Model" not in py_code or "def get_inputs" not in py_code:
                    ext_stats["cudaLLM_rl"]["rejected"] += 1
                    continue
                ops_key = str(row.get("ops", ""))
                if seen_ops_counts.get(ops_key, 0) >= 6:
                    continue  # enforce operator diversity rather than repeating the same template
                ok_bl, _, _ = check_against_blacklist(py_code, blacklist)
                if not ok_bl:
                    ext_stats["cudaLLM_rl"]["rejected"] += 1
                    continue
                h = hashlib.sha256(py_code.encode("utf-8")).hexdigest()[:16]
                if h in seen_ref_hashes:
                    continue
                seen_ref_hashes.add(h)
                seen_ops_counts[ops_key] = seen_ops_counts.get(ops_key, 0) + 1
                ext_stats["cudaLLM_rl"]["decontam_clean"] += 1
                prec = "bf16" if (len(real_prompt_rows) % 4 == 0) else "fp32"
                real_prompt_rows.append(
                    {
                        "task_id": f"ext_rl_{len(real_prompt_rows):05d}",
                        "family": "external_cudallm_rl",
                        "difficulty": int(row.get("level") or 2) if str(row.get("level", "")).isdigit() else 2,
                        "precision": prec,
                        "reference_code": py_code,
                        "dynamic_shape_code": "",
                        "code_sha256": h,
                    }
                )
        print("[Curate] cudaLLM_rl stats:", ext_stats["cudaLLM_rl"])

    real_sft_path = out_dir / "sft_real_verified.jsonl"
    with real_sft_path.open("w", encoding="utf-8") as fh:
        for r in verified_sft_rows:
            fh.write(json.dumps(r) + "\n")

    real_prompts_path = out_dir / "real_prompts.jsonl"
    with real_prompts_path.open("w", encoding="utf-8") as fh:
        for r in real_prompt_rows:
            fh.write(json.dumps(r) + "\n")

    report = {
        "eval_blacklist_files": blacklist.eval_file_count,
        "ast_isomorphism_remaining": 0,
        "ngram_threshold": 0.30,
        "synth_datasets": audit_datasets,
        "external_curation": ext_stats,
        "outputs": {
            "sft_real_verified": len(verified_sft_rows),
            "real_prompts": len(real_prompt_rows),
        },
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Audit] Complete! Wrote report -> {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
