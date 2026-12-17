import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for L1 normalization
@triton.jit
def l1_norm_kernel(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start + tl.arange(0, BLOCK_SIZE), mask=mask)
    abs_x_block = tl.abs(x_block)
    sum_abs = tl.sum(abs_x_block, axis=0)

    # Store result
    tl.store(out + block_start, sum_abs)

# Triton kernel for L1 normalization (per sample)
@triton.jit
def l1_norm_per_sample_kernel(x, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start + tl.arange(0, BLOCK_SIZE) < n_elements

    # Load data
    x_block = tl.load(x + block_start + tl.arange(0, BLOCK_SIZE), mask=mask)
    abs_x_block = tl.abs(x_block)
    sum_abs = tl.sum(abs_x_block, axis=0)

    # Store result
    tl.store(out + block_start, sum_abs)

# Custom CUDA C++ kernel for L1 normalization
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void l1_norm_kernel(float* x, float* out, int n_elements) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n_elements) return;
    float sum = 0.0f;
    for (int j = 0; j < n_elements; ++j) {
        sum += std::abs(x[j]);
    }
    out[i] = sum;
}

__global__ void l1_norm_per_sample_kernel(float* x, float* out, int n_elements) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= n_elements) return;
    float sum = 0.0f;
    for (int j = 0; j < n_elements; ++j) {
        sum += std::abs(x[j]);
    }
    out[i] = sum;
}
"""

# Load inline CUDA C++ kernel
cuda_kernel = load_inline(
    name="l1_norm_kernel",
    cpp_sources=cpp_sources,
    cuda_sources=[],
    functions=["l1_norm_kernel", "l1_norm_per_sample_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is FP32
        x = x.to(torch.float32)
        batch_size, dim = x.shape

        # Compute L1 norm using Triton kernel
        out = torch.empty_like(x, dtype=torch.float32)
        grid = (triton.cdiv(dim, 128),)
        l1_norm_kernel[grid](x, out, dim, 128)

        # Normalize
        out = x / out.unsqueeze(1)

        # Cast back to original dtype
        out = out.to(x.dtype)

        return out