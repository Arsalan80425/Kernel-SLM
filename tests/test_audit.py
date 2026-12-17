"""Unit tests for isolated AST isomorphism & 8-gram decontamination engine."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from audit.curate_hybrid_data import extract_cudallm_sft_pair, normalize_kernelbook_py, normalize_kernelbook_triton
from audit.decontaminate import (
    audit_jsonl_dataset,
    build_eval_blacklist,
    canonical_ast_hash,
    check_against_blacklist,
)


def test_external_extractors_and_inductor_filter() -> None:
    sample_prompt = (
        "Intro...\nNow you are given the below PyTorch model:\n"
        "```python\nimport torch\nimport torch.nn as nn\nclass Model(nn.Module):\n"
        "    def forward(self, x): return x\ndef get_inputs(): return [torch.randn(4)]\n"
        "def get_init_inputs(): return []\n```\nPlease respond."
    )
    sample_resp = (
        "Think about memory coalescing.\n"
        "```python\nimport torch\nclass ModelNew(torch.nn.Module):\n    pass\n```"
    )
    parsed = extract_cudallm_sft_pair(sample_prompt, sample_resp)
    assert parsed is not None
    ref, think, cand = parsed
    assert "class Model" in ref and "coalescing" in think and "class ModelNew" in cand

    kb_py = (
        "import torch\nimport torch.nn as nn\n"
        "class SumAgg(nn.Module):\n    def forward(self, x): return torch.sum(x, dim=1)\n"
        "def get_inputs(): return [torch.rand(4, 4)]\n"
        "def get_init_inputs(): return [[], {}]\n"
    )
    norm = normalize_kernelbook_py(kb_py, "SumAgg")
    assert norm is not None and "class Model" in norm
    ns: dict = {}
    exec(norm, ns)
    assert ns["get_init_inputs"]() == []

    inductor_code = "from torch._inductor.runtime import triton_helpers\nclass SumAggNew: pass"
    assert normalize_kernelbook_triton(inductor_code, "SumAgg") is None


def test_decontaminate_blocks_renamed_clones_and_allows_novel_tasks() -> None:
    heldout_code = '''
"""Original heldout task docstring"""
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        y = self.proj(x)
        return torch.nn.functional.gelu(y) * 1.5
'''
    renamed_clone = '''
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, width: int = 512):
        super().__init__()
        self.proj = nn.Linear(width, width)

    def forward(self, hidden_states):
        out = self.proj(hidden_states)
        return torch.nn.functional.gelu(out) * 9.0
'''
    novel_code = '''
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, vals, weights, ids):
        acc = torch.zeros((16, vals.shape[1]), device=vals.device)
        acc.index_add_(0, ids, vals * weights.unsqueeze(-1))
        return torch.nn.functional.silu(acc)
'''
    assert canonical_ast_hash(heldout_code) == canonical_ast_hash(renamed_clone)
    assert canonical_ast_hash(heldout_code) != canonical_ast_hash(novel_code)

    with tempfile.TemporaryDirectory() as tmp:
        kb_dir = Path(tmp) / "kb" / "level1"
        kb_dir.mkdir(parents=True)
        (kb_dir / "1_test.py").write_text(heldout_code, encoding="utf-8")

        bl = build_eval_blacklist(kb_dir.parent)
        ok_clone, reason_clone, _ = check_against_blacklist(renamed_clone, bl)
        assert not ok_clone and reason_clone == "ast_isomorphic"

        ok_novel, reason_novel, _ = check_against_blacklist(novel_code, bl)
        assert ok_novel and reason_novel == "clean"

        in_jsonl = Path(tmp) / "mixed.jsonl"
        out_jsonl = Path(tmp) / "clean.jsonl"
        in_jsonl.write_text(
            json.dumps({"task_id": "clone", "reference_code": renamed_clone})
            + "\n"
            + json.dumps({"task_id": "novel", "reference_code": novel_code})
            + "\n",
            encoding="utf-8",
        )
        rep = audit_jsonl_dataset(input_jsonl=in_jsonl, clean_output_jsonl=out_jsonl, blacklist=bl)
        assert rep["scanned"] == 2
        assert rep["kept"] == 1
        assert rep["rejected_ast_isomorphic"] == 1
