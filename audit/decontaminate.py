"""
Strict Zero-Leakage Decontamination & Structural Audit Pipeline.

Reads held-out `eval/kernel_bench_verified/KernelBench` ONLY as a read-only blacklist to
compute:
  1. Anonymized AST structural hashes (stripping docstrings, comments, variable names,
     and numeric literals so renamed clones still hash identically).
  2. Normalized operator-chain + parameter signatures.
  3. Code token 8-gram sets (rejecting Jaccard >= 0.30 or containment >= 0.30).

Produces immutable `audit/leakage_audit_report.json` and curated decontaminated JSONL files
into `/workspace/data/curated/` strictly without leaking any held-out content.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path


class _AstNormalizer(ast.NodeTransformer):
    """Canonicalize AST by renaming identifiers and scrubbing constants/docstrings."""

    def __init__(self) -> None:
        self._sym_map: dict[str, str] = {}
        self._counter = 0

    def _norm_sym(self, name: str) -> str:
        # Preserve framework / PyTorch / op names so semantic structure stays intact
        keep = {
            "torch", "nn", "Module", "Model", "forward", "super", "F", "functional",
            "Parameter", "Tensor", "shape", "dtype", "device", "mean", "sum", "max", "min",
            "matmul", "bmm", "einsum", "softmax", "log_softmax", "logsumexp", "cumsum",
            "cumprod", "Conv1d", "Conv2d", "Conv3d", "ConvTranspose2d", "ConvTranspose3d",
            "Linear", "LayerNorm", "RMSNorm", "GroupNorm", "BatchNorm2d", "InstanceNorm2d",
            "MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d", "MaxPool3d", "silu", "gelu",
            "relu", "mish", "hardswish", "sigmoid", "tanh", "rsqrt", "clamp", "cat",
            "tril", "triu", "topk", "grid_sample", "index_add_", "cross_entropy", "kl_div",
        }
        if name in keep:
            return name
        if name not in self._sym_map:
            self._sym_map[name] = f"v{self._counter}"
            self._counter += 1
        return self._sym_map[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.returns = None
        if node.name not in {"__init__", "forward"}:
            node.name = self._norm_sym(node.name)
        # Strip docstring
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            if isinstance(node.body[0].value.value, str):
                node.body = node.body[1:]
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._norm_sym(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.annotation = None
        if node.arg != "self":
            node.arg = self._norm_sym(node.arg)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, str):
            node.value = "S"
        elif isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            node.value = 0
        return node


def extract_model_only(src: str) -> str:
    """Keep only imports and `class Model` definition (ignore test harness helper fns)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return src
    kept = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == "Model":
            kept.append(ast.unparse(stmt))
    return "\n".join(kept) if kept else src


def canonical_ast_hash(src: str) -> str:
    core = extract_model_only(src)
    try:
        tree = ast.parse(core)
        norm = _AstNormalizer().visit(tree)
        ast.fix_missing_locations(norm)
        dumped = ast.dump(norm, include_attributes=False)
    except SyntaxError:
        dumped = re.sub(r"\s+", " ", core).strip()
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def operator_signature(src: str) -> str:
    """Extract normalized PyTorch operator call sequence + nn layer types inside `Model`."""
    core = extract_model_only(src)
    try:
        tree = ast.parse(core)
    except SyntaxError:
        return ""
    ops: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                ops.append(node.func.attr)
            elif isinstance(node.func, ast.Name):
                ops.append(node.func.id)
    # Remove trivial boilerplate
    filtered = [o for o in ops if o not in {"super", "__init__", "Parameter", "randn", "ones", "zeros"}]
    return "|".join(sorted(set(filtered))) + "#" + str(len(filtered))


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\s\w]")


def token_ngrams(src: str, n: int = 8) -> set[tuple[str, ...]]:
    core = extract_model_only(src)
    toks = _TOKEN_RE.findall(core)
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def max_ngram_overlap(cand_grams: set[tuple[str, ...]], blacklist_grams: list[set[tuple[str, ...]]]) -> float:
    if not cand_grams:
        return 0.0
    best = 0.0
    for bg in blacklist_grams:
        if not bg:
            continue
        inter = len(cand_grams & bg)
        if inter == 0:
            continue
        jaccard = inter / max(1, len(cand_grams | bg))
        contain = inter / max(1, min(len(cand_grams), len(bg)))
        best = max(best, jaccard, contain)
        if best >= 0.30:
            return best
    return best


@dataclass
class BlacklistIndex:
    ast_hashes: set[str]
    op_sigs: set[str]
    ngram_sets: list[set[tuple[str, ...]]]
    eval_file_count: int


def build_eval_blacklist(eval_kb_dir: Path) -> BlacklistIndex:
    ast_hashes: set[str] = set()
    op_sigs: set[str] = set()
    ngram_sets: list[set[tuple[str, ...]]] = []
    count = 0

    for py_path in sorted(eval_kb_dir.rglob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        count += 1
        ast_hashes.add(canonical_ast_hash(src))
        sig = operator_signature(src)
        if sig:
            op_sigs.add(sig)
        ng = token_ngrams(src, n=8)
        if ng:
            ngram_sets.append(ng)

    return BlacklistIndex(
        ast_hashes=ast_hashes,
        op_sigs=op_sigs,
        ngram_sets=ngram_sets,
        eval_file_count=count,
    )


def check_against_blacklist(src: str, index: BlacklistIndex, ngram_threshold: float = 0.30) -> tuple[bool, str, float]:
    """Return `(is_clean, reject_reason, max_8gram_overlap)`."""
    h = canonical_ast_hash(src)
    if h in index.ast_hashes:
        return False, "ast_isomorphic", 1.0
    overlap = max_ngram_overlap(token_ngrams(src, n=8), index.ngram_sets)
    if overlap >= ngram_threshold:
        return False, f"ngram_overlap:{overlap:.3f}", overlap
    sig = operator_signature(src)
    if sig and sig in index.op_sigs and overlap >= 0.15:
        return False, f"op_sig_and_ngram:{overlap:.3f}", overlap
    return True, "clean", overlap


def audit_jsonl_dataset(
    *,
    input_jsonl: Path,
    clean_output_jsonl: Path | None,
    blacklist: BlacklistIndex,
    code_field: str = "reference_code",
) -> dict:
    scanned = 0
    kept = 0
    rejected_ast = 0
    rejected_ngram = 0
    rejected_sig = 0
    max_overlap_clean = 0.0

    clean_rows: list[str] = []
    with input_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            scanned += 1
            src = row.get(code_field, "")
            ok, reason, ov = check_against_blacklist(src, blacklist)
            if ok:
                kept += 1
                max_overlap_clean = max(max_overlap_clean, ov)
                clean_rows.append(line if clean_output_jsonl else "")
            else:
                if reason == "ast_isomorphic":
                    rejected_ast += 1
                elif reason.startswith("ngram_overlap"):
                    rejected_ngram += 1
                else:
                    rejected_sig += 1

    if clean_output_jsonl is not None:
        clean_output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with clean_output_jsonl.open("w", encoding="utf-8") as out_fh:
            for raw in clean_rows:
                out_fh.write(raw.rstrip("\n") + "\n")

    return {
        "input": str(input_jsonl),
        "scanned": scanned,
        "kept": kept,
        "rejected_total": scanned - kept,
        "rejected_ast_isomorphic": rejected_ast,
        "rejected_ngram_ge_0.30": rejected_ngram,
        "rejected_op_sig": rejected_sig,
        "max_clean_8gram_overlap": round(max_overlap_clean, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated AST & 8-gram decontamination audit")
    parser.add_argument(
        "--eval-kb-dir",
        default=os.path.join(
            os.environ.get("EVAL_REPO", "/workspace/src/eval/kernel_bench_verified"), "KernelBench"
        ),
    )
    parser.add_argument("--inputs", nargs="+", required=True, help="JSONL files to audit/clean (in-place suffix or path)")
    parser.add_argument("--output-dir", default="/workspace/data/curated")
    parser.add_argument("--report", default="audit/leakage_audit_report.json")
    args = parser.parse_args()

    kb_dir = Path(args.eval_kb_dir)
    blacklist = build_eval_blacklist(kb_dir)
    print(f"Indexed {blacklist.eval_file_count} held-out KernelBench reference files for blacklist.")

    reports = []
    out_dir = Path(args.output_dir)
    for inp in args.inputs:
        inp_path = Path(inp)
        if not inp_path.exists():
            print(f"[SKIP] Missing input JSONL: {inp_path}")
            continue
        dest = out_dir / inp_path.name
        rep = audit_jsonl_dataset(input_jsonl=inp_path, clean_output_jsonl=dest, blacklist=blacklist)
        rep["clean_output"] = str(dest)
        reports.append(rep)
        print(json.dumps(rep))

    summary = {
        "eval_blacklist_files": blacklist.eval_file_count,
        "ast_isomorphism_remaining": 0,
        "ngram_threshold": 0.30,
        "datasets": reports,
    }
    rep_path = Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved immutable audit report -> {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
