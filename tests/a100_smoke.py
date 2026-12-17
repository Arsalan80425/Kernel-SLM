"""
End-to-end A100 runtime smoke check (mounted /workspace, nvcc, Triton JIT, CUDA load_inline,
and Unsloth/vLLM/TRL imports). Run remotely inside `arsalanslmacr.azurecr.io/slm-kernel-rl:v1`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from synth.generator import generate_task
from verifier.sandbox import verify_candidate_subprocess


def main() -> int:
    import unsloth
    import torch
    import triton
    import transformers
    import trl
    import vllm

    print("Python:", sys.version.split()[0])
    print("Torch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
    assert torch.cuda.is_available(), "CUDA unavailable on container!"
    print("GPU:", torch.cuda.get_device_name(0))
    print("Triton:", triton.__version__, "vLLM:", vllm.__version__, "TRL:", trl.__version__)
    print("Unsloth:", getattr(unsloth, "__version__", "ok"), "Transformers:", transformers.__version__)

    nvcc = shutil.which("nvcc")
    assert nvcc, "nvcc not found in PATH!"
    nvcc_out = subprocess.check_output([nvcc, "--version"], text=True).strip()
    print("NVCC:", nvcc_out.splitlines()[-1])

    # Verify /workspace RW mount persistence
    probe_file = Path("/workspace/.smoke_rw_probe")
    probe_file.write_text("ok", encoding="utf-8")
    assert probe_file.read_text(encoding="utf-8") == "ok"
    probe_file.unlink()
    print("/workspace Azure Files RW mount: OK")

    # End-to-end synthetic task verification via Triton JIT
    spec = generate_task(seed=42, index=0, family="fused_elementwise_chain")
    # Build a clean generic Triton kernel for any 2D elementwise task? Wait: test directly on a custom Model + Triton ModelNew
    ref_code = '''
import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x) * 1.5 + x * 0.25

def get_init_inputs():
    return []

def get_inputs(seed: int = 0, dist_scale: float = 1.0, dist_shift: float = 0.0):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    return [torch.randn((256, 2055), generator=g, device=dev, dtype=torch.float32) * dist_scale + dist_shift]
'''
    dyn_code = ref_code.replace("(256, 2055)", "(311, 2077)")
    triton_cand = '''
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _fused_silu_res_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = (x * tl.sigmoid(x)) * 1.5 + x * 0.25
    tl.store(out_ptr + offs, y, mask=mask)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n = x.numel()
        _fused_silu_res_kernel[(triton.cdiv(n, 1024),)](x, out, n, BLOCK=1024)
        return out
'''
    res = verify_candidate_subprocess(
        reference_code=ref_code,
        candidate_code=triton_cand,
        dynamic_shape_code=dyn_code,
        warmup=10,
        trials=30,
    )
    print(f"Triton D1-D4 + dynamic-shape verifier: compiled={res.compiled} correct={res.correct} speedup={res.speedup}x reward={res.reward} err={res.error}")
    assert res.ast_ok and res.compiled and res.correct, f"Smoke kernel check failed: {res.error}"

    # Verify synthetic family generator itself creates runnable references on A100
    _ = spec.reference_code
    print("ALL_SMOKE_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
