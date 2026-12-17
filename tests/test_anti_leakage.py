"""Automated zero-leakage guard tests verifying strict isolation of held-out eval."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIRS = [REPO_ROOT / "synth", REPO_ROOT / "verifier", REPO_ROOT / "train"]

FORBIDDEN_LEAK_TOKENS = (
    "kernel_bench_verified",
    "ScalingIntelligence",
    "KernelBench",
    "hidden_tests",
    "eval/kernel_bench",
    "eval\\kernel_bench",
    "eval_harness",
)


def test_training_modules_do_not_reference_heldout_eval() -> None:
    violations: list[str] = []
    for directory in TRAINING_DIRS:
        for py_file in directory.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in FORBIDDEN_LEAK_TOKENS:
                if token in content:
                    violations.append(f"{py_file.relative_to(REPO_ROOT)} contains '{token}'")

            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("eval") or "kernel_bench" in alias.name or "audit" in alias.name:
                            violations.append(f"{py_file.name} imports forbidden module {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod.startswith("eval") or "kernel_bench" in mod or mod.startswith("audit"):
                        violations.append(f"{py_file.name} imports from forbidden module {mod}")

    assert not violations, "Anti-leakage violations found:\n" + "\n".join(violations)


def test_azure_sync_defaults_exclude_eval() -> None:
    submit_src = (REPO_ROOT / "azure" / "submit_job.py").read_text(encoding="utf-8")
    tree = ast.parse(submit_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "sync_code_to_share":
            defaults = [ast.unparse(d) for d in node.args.kw_defaults if d is not None]
            assert "False" in defaults, "sync_code_to_share must default include_eval=False"
            return
    raise AssertionError("sync_code_to_share function not found")
