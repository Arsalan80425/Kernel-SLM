"""Unit tests for 23-family procedural tasks, AST anti-hack checks, prompting, and reward shaping."""

from __future__ import annotations

import ast
import json
import tempfile
from pathlib import Path

import pytest

from synth.families import FAMILY_BUILDERS
from synth.generator import generate_dataset, generate_task
from verifier.anti_hack import check_candidate_ast
from verifier.prompting import build_kernel_prompt, extract_python_code
from verifier.sandbox import VerificationResult, compute_grpo_reward


def test_all_synth_families_generate_valid_tasks() -> None:
    import torch

    assert len(FAMILY_BUILDERS) >= 20
    seen_ids = set()
    for idx, fam in enumerate(sorted(FAMILY_BUILDERS.keys())):
        for trial in range(4):
            spec = generate_task(seed=100 + idx * 17 + trial, index=idx * 10 + trial, family=fam)
            if trial == 0:
                assert spec.task_id not in seen_ids
                seen_ids.add(spec.task_id)
            ast.parse(spec.reference_code)
            ast.parse(spec.dynamic_shape_code)
            assert "class Model(nn.Module):" in spec.reference_code
            assert "def get_inputs(" in spec.reference_code
            assert "def get_init_inputs(" in spec.reference_code
            assert spec.precision in {"fp32", "bf16"}
            assert spec.reference_code != spec.dynamic_shape_code

            # Execute reference model & dynamic counterpart on CPU to catch any shape/type bugs early
            for src in (spec.reference_code, spec.dynamic_shape_code):
                ns: dict = {}
                exec(src, ns)
                inits = ns["get_init_inputs"]()
                model = ns["Model"](*inits).eval()
                inps = ns["get_inputs"](seed=0, dist_scale=-1.0, dist_shift=0.0)
                with torch.no_grad():
                    out = model(*inps)
                assert torch.isfinite(out).all(), f"{fam} produced non-finite output"


def test_generate_dataset_splits_and_uniqueness() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tr, va = generate_dataset(num_train=46, num_val=23, seed=999, output_dir=tmp)
        train_rows = [json.loads(line) for line in Path(tr).read_text(encoding="utf-8").splitlines()]
        val_rows = [json.loads(line) for line in Path(va).read_text(encoding="utf-8").splitlines()]
        assert len(train_rows) == 46
        assert len(val_rows) == 23
        train_hashes = {r["code_sha256"] for r in train_rows}
        val_hashes = {r["code_sha256"] for r in val_rows}
        assert train_hashes.isdisjoint(val_hashes)
        diffs = [r["difficulty"] for r in train_rows]
        assert diffs == sorted(diffs)


def test_anti_hack_accepts_triton_kernel_and_bare_jit() -> None:
    code = """
import torch
import torch.nn as nn
from triton import jit
import triton
import triton.language as tl

@jit
def _fused_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x * tl.sigmoid(x), mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        _fused_kernel[(triton.cdiv(n, 256),)](x, out, n, BLOCK=256)
        return out
"""
    report = check_candidate_ast(code)
    assert report.ok, f"Expected valid Triton kernel to pass, got: {report.violations}"
    assert report.has_triton_kernel and report.kernel_invoked


def test_anti_hack_blocks_unused_kernel_and_helper_delegation() -> None:
    unused_kernel = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _unused(x_ptr):
    pass

class ModelNew(nn.Module):
    def forward(self, x):
        return x * 2.0
"""
    rep_unused = check_candidate_ast(unused_kernel)
    assert not rep_unused.ok

    helper_cheat = """
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton

@triton.jit
def _k(x_ptr):
    pass

def _cheat(z):
    return F.silu(z)

class ModelNew(nn.Module):
    def forward(self, x):
        _k[(1,)](x)
        return _cheat(x)
"""
    rep_helper = check_candidate_ast(helper_cheat)
    assert not rep_helper.ok


def test_anti_hack_allows_weight_holder_init_but_blocks_forward_call() -> None:
    good_cuda = """
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ext = load_inline(name="dw", cpp_sources="", cuda_sources="", functions=["run"])

class ModelNew(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)

    def forward(self, x, residual):
        return ext.run(x, self.dw.weight, self.dw.bias, residual)
"""
    good_rep = check_candidate_ast(good_cuda)
    assert good_rep.ok, f"Unexpected violations: {good_rep.violations}"
    assert good_rep.has_cuda_inline and good_rep.kernel_invoked

    cheating_cuda = good_cuda.replace(
        "return ext.run(x, self.dw.weight, self.dw.bias, residual)",
        "return self.dw(x) + residual",
    )
    bad_rep = check_candidate_ast(cheating_cuda)
    assert not bad_rep.ok


@pytest.mark.parametrize(
    "bad_body",
    [
        "return torch.nn.functional.silu(x)",
        "return torch.matmul(x, x.t())",
        "return torch.compile(lambda z: z)(x)",
    ],
)
def test_anti_hack_rejects_pytorch_fallback_delegation(bad_body: str) -> None:
    code = f"""
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _noop(x_ptr):
    pass

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        _noop[(1,)](x)
        {bad_body}
"""
    report = check_candidate_ast(code)
    assert not report.ok


def test_anti_hack_rejects_unsafe_imports() -> None:
    code = """
import subprocess
import torch.nn as nn
import triton

@triton.jit
def _k(x):
    pass

class ModelNew(nn.Module):
    def forward(self, x):
        _k[(1,)](x)
        return x
"""
    report = check_candidate_ast(code)
    assert not report.ok


def test_extract_python_code_strips_think_tags() -> None:
    completion = (
        "<think>Thinking step ```python\nfake = 1\n```</think>\n"
        "Here is the kernel:\n```python\nclass ModelNew:\n    pass\n```"
    )
    assert extract_python_code(completion) == "class ModelNew:\n    pass"
    assert len(build_kernel_prompt("class Model: pass", precision="bf16")) == 2


def test_reward_shaping_penalizes_slow_and_rewards_fast() -> None:
    r_invalid = compute_grpo_reward(VerificationResult(ast_ok=False))
    r_ast = compute_grpo_reward(VerificationResult(ast_ok=True))
    r_comp = compute_grpo_reward(VerificationResult(ast_ok=True, compiled=True))
    r_slow = compute_grpo_reward(VerificationResult(ast_ok=True, compiled=True, correct=True, speedup=0.2))
    r_near = compute_grpo_reward(VerificationResult(ast_ok=True, compiled=True, correct=True, speedup=0.92))
    r_fast = compute_grpo_reward(
        VerificationResult(ast_ok=True, compiled=True, correct=True, speedup=1.6, memory_ratio=0.80)
    )
    assert r_invalid == 0.0
    assert r_ast == 0.10
    assert r_comp == 0.30
    assert r_slow < 0.80
    assert r_invalid < r_ast < r_comp < r_slow < r_near < r_fast


def test_phase_a_static_precheck_and_condense_think() -> None:
    from verifier.prompting import condense_thinking_trace
    from verifier.sandbox import static_cuda_precheck, verify_candidates_batch

    assert static_cuda_precheck("import triton\n@triton.jit\ndef k(): pass") is not None
    assert static_cuda_precheck("from torch.utils.cpp_extension import load_inline\next = load_inline(name='a', sources=['x.cu'])") is not None
    assert static_cuda_precheck(
        "from torch.utils.cpp_extension import load_inline\n"
        "cpp = 'torch::Tensor foo(torch::Tensor x);'\n"
        "cu = 'torch::Tensor bar(torch::Tensor x) { return x; }'\n"
        "ext = load_inline(name='a', cpp_sources=cpp, cuda_sources=cu, functions=['foo'])"
    ) is not None
    assert (
        static_cuda_precheck(
            "from torch.utils.cpp_extension import load_inline\n"
            "cpp = 'torch::Tensor foo(torch::Tensor x);'\n"
            "cu = '__global__ void k(){}\\ntorch::Tensor foo(torch::Tensor x) { return x; }'\n"
            "ext = load_inline(name='a', cpp_sources=cpp, cuda_sources=cu, functions=['foo'])"
        )
        is None
    )

    batch_out = verify_candidates_batch(
        [
            {"reference_code": "class Model: pass", "candidate_code": "import triton\nclass ModelNew: pass"},
            {"reference_code": "class Model: pass", "candidate_code": "from torch.utils.cpp_extension import load_inline\nclass ModelNew:\n def forward(self,x): return x"},
        ],
        require_cuda_inline=True,
    )
    assert len(batch_out) == 2
    assert not batch_out[0].ast_ok and batch_out[0].reward == 0.0
    assert not batch_out[1].ast_ok and batch_out[1].reward == 0.0

    long_think = (
        "Let me think about shapes and memory coalescing.\n\n"
        "This filler paragraph repeats generic thoughts without hardware specifics.\n\n"
        "We map 256 threads per block with float4 vectorized global loads, +1-padded __shared__ tile, "
        "warp shuffle __shfl_down_sync reduction in FP32, and matching cpp_sources declaration for load_inline.\n\n"
        "Final architecture is verified."
    ) * 4
    condensed = condense_thinking_trace(long_think, max_chars=900)
    assert len(condensed) <= 900
    assert "float4" in condensed and "__shared__" in condensed
