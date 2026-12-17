"""Prompt builders and structured code extraction helpers."""

from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are an expert NVIDIA GPU kernel engineer targeting NVIDIA A100 80GB PCIe (SM80: 108 SMs, "
    "164 KB shared memory/SM, 1,935 GB/s HBM2e bandwidth, TF32/BF16 Tensor Cores).\n"
    "Rewrite the provided PyTorch `Model` into a faster `class ModelNew(nn.Module)` using custom CUDA C++ "
    "kernels compiled via `torch.utils.cpp_extension.load_inline` (do NOT use `@triton.jit`).\n\n"
    "Key Engineering Directives:\n"
    "1. Preserve the exact constructor signature (`ModelNew.__init__`), parameter/buffer names, `forward(...)` "
    "signature, output shape, and dynamic tensor dtype (`x.dtype`, supporting both FP32 and BF16 cleanly).\n"
    "2. Fuse sequential memory-bound ops into single-pass vectorized loads/stores (`float4` / `__nv_bfloat162`) "
    "and use FP32 accumulators inside warp-shuffle (`__shfl_down_sync`) reduction/Welford/online-softmax/GEMM loops before casting back to `x.dtype`.\n"
    "3. Exploit SM80 algebraic & memory optimizations: online softmax, Welford single-pass variance, "
    "ConvTranspose/Conv + Pooling/bias/activation folding, and `+1`-padded `__shared__` tiling to avoid bank conflicts.\n"
    "4. Do NOT call high-level PyTorch fallback ops (`torch.nn.functional.*`, `torch.matmul`, `nn.Conv2d`, etc.) "
    "inside `ModelNew.forward` or helper functions—implement the compute in custom CUDA C++ kernels.\n"
    "5. Never hardcode input batch/channel/spatial sizes into launch grids; derive all grid dims dynamically from `.shape`.\n"
    "6. Exact `load_inline` boilerplate (NEVER pass `sources=`; ALWAYS declare every bound function in `cpp_sources`):\n"
    "   `cpp_sources = 'torch::Tensor my_op(torch::Tensor x);'`\n"
    "   `cuda_sources = '#include <torch/extension.h>\\n#include <cuda_runtime.h>\\n__global__ void k(...) { ... }\\ntorch::Tensor my_op(torch::Tensor x) { ... }'`\n"
    "   `ext = load_inline(name='ext_name', cpp_sources=cpp_sources, cuda_sources=cuda_sources, functions=['my_op'], verbose=False)`\n"
    "7. Keep `<think>` concise and hardware-dense (~200-500 tokens: shapes, grid/block mapping, tiling/vectorization, binding types), then output ONE clean runnable ```python ... ``` block containing `class ModelNew(nn.Module)`."
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def render_chat_prompt(
    tokenizer,
    messages: list[dict[str, str]],
    enable_thinking: bool = True,
) -> str:
    """Render chat messages while safely controlling Qwen3 `<think>` mode across tokenizers."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_kernel_prompt(
    reference_code: str,
    gpu_name: str = "NVIDIA A100 80GB PCIe (SM80)",
    precision: str = "fp32",
) -> list[dict[str, str]]:
    prec_note = (
        "FP32 with PyTorch TF32 enabled (`torch.set_float32_matmul_precision('high')`)"
        if precision == "fp32"
        else f"{precision.upper()} (`torch.bfloat16` inputs/parameters—keep accumulators in fp32 and cast output to `x.dtype`)"
    )
    user_msg = (
        f"Target hardware: {gpu_name}\n"
        f"Target precision: {prec_note}\n\n"
        "Reference PyTorch module:\n"
        "```python\n"
        f"{reference_code.strip()}\n"
        "```\n\n"
        "Write `class ModelNew(nn.Module)` implementing custom CUDA C++ kernels via `torch.utils.cpp_extension.load_inline` "
        "(include matching function declarations in `cpp_sources` and implementations in `cuda_sources`, never pass `sources=`, "
        "and do NOT use `@triton.jit`). Provide only runnable Python inside ```python ... ```."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_repair_prompt(
    reference_code: str,
    prior_code: str,
    error_feedback: str,
    gpu_name: str = "NVIDIA A100 80GB PCIe (SM80)",
    precision: str = "fp32",
) -> list[dict[str, str]]:
    msgs = build_kernel_prompt(reference_code, gpu_name=gpu_name, precision=precision)
    msgs.append({"role": "assistant", "content": f"```python\n{prior_code.strip()}\n```"})
    msgs.append(
        {
            "role": "user",
            "content": (
                "Execution/Verification feedback on your previous `ModelNew`:\n"
                f"```\n{error_feedback.strip()[:2000]}\n```\n"
                "Fix the compiler error, numerical mismatch (across normal/scaled/negative distributions), "
                "or performance bottleneck (coalescing, tiling, shared memory, fusion). "
                "Return the complete corrected implementation inside ```python ... ```."
            ),
        }
    )
    return msgs


def condense_thinking_trace(thinking: str, max_chars: int = 1600) -> str:
    """Condense verbose CoT traces to crisp hardware-dense reasoning (ConCuR-style, <=max_chars)."""
    text = (thinking or "").strip()
    if len(text) <= max_chars:
        return text
    kw = (
        "shape", "stride", "grid", "block", "thread", "warp", "__shared__", "shared memory",
        "float4", "bfloat16", "welford", "shfl", "coalesc", "bank", "register", "tile",
        "fuse", "accum", "load_inline", "cpp_sources", "cuda_sources", "dtype", "sm80",
    )
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paras) <= 1:
        paras = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    scored = []
    for idx, p in enumerate(paras):
        low = p.lower()
        hits = sum(1 for k in kw if k in low)
        # Keep opening problem summary and concluding plan alongside dense HW paragraphs
        bonus = 3 if idx == 0 or idx == len(paras) - 1 else 0
        scored.append((hits + bonus, idx, p))
    chosen: list[tuple[int, str]] = []
    total_len = 0
    for _score, idx, p in sorted(scored, key=lambda x: (-x[0], x[1])):
        add_len = len(p) + (2 if chosen else 0)
        if total_len + add_len <= max_chars or not chosen:
            chosen.append((idx, p[: max_chars] if not chosen and len(p) > max_chars else p))
            total_len += add_len
    chosen.sort(key=lambda x: x[0])
    out = "\n\n".join(p for _, p in chosen).strip()
    if len(out) > max_chars:
        cut = out[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        out = cut or out[:max_chars]
    return out


def extract_python_code(completion: str) -> str:
    """Extract the final Python block from model completion (strips thinking blocks cleanly)."""
    cleaned = re.sub(r"<think>.*?</think>", "", completion, flags=re.DOTALL)
    # Also strip an unclosed leading <think> if model spent tokens thinking before closing
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    matches = _CODE_BLOCK_RE.findall(cleaned)
    if matches:
        return matches[-1].strip()
    # Fallback: check full raw string in case closing </think> was omitted before code fence
    matches_all = _CODE_BLOCK_RE.findall(completion)
    if matches_all:
        return matches_all[-1].strip()
    if "class ModelNew" in cleaned:
        return cleaned.strip()
    return ""
