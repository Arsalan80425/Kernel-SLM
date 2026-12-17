import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for cumulative sum along a specified dimension
@triton.jit
def cumsum_kernel(x, y, n_elements, dim, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    if dim == 0:
        # Cumulative sum along the first dimension
        x = x[offset]
        y = y[offset]
        y[0] = x[0]
        for i in range(1, BLOCK_SIZE):
            y[i] = x[i] + y[i - 1]
    elif dim == 1:
        # Cumulative sum along the second dimension
        x = x[offset]
        y = y[offset]
        y[0] = x[0]
        for i in range(1, BLOCK_SIZE):
            y[i] = x[i] + y[i - 1]
    else:
        # For higher dimensions, we assume the input is flattened
        # and the cumulative sum is applied along the flattened dimension
        x = x[offset]
        y = y[offset]
        y[0] = x[0]
        for i in range(1, BLOCK_SIZE):
            y[i] = x[i] + y[i - 1]

# Triton kernel launcher
def cumsum_triton(x, dim):
    n_elements = x.numel()
    y = torch.empty_like(x)
    grid = (triton.cdiv(n_elements, 128),)
    cumsum_kernel[grid](x, y, n_elements, dim, 128)
    return y

# CUDA C++ kernel for cumulative sum along a specified dimension
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdio.h>

__global__ void cumsum_kernel(float* x, float* y, int n_elements, int dim) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_elements) return;

    if (dim == 0) {
        if (idx == 0) {
            y[idx] = x[idx];
        } else {
            y[idx] = x[idx] + y[idx - 1];
        }
    } else if (dim == 1) {
        if (idx == 0) {
            y[idx] = x[idx];
        } else {
            y[idx] = x[idx] + y[idx - 1];
        }
    } else {
        if (idx == 0) {
            y[idx] = x[idx];
        } else {
            y[idx] = x[idx] + y[idx - 1];
        }
    }
}
"""

# Load CUDA C++ kernel
cumsum_cuda = load_inline(
    name="cumsum_cuda",
    cpp_sources=cpp_sources,
    functions=["cumsum_kernel"],
    verbose=False
)

# Custom model class using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        if x.dtype == torch.float32:
            if x.dim() == 1:
                return cumsum_triton(x, self.dim)
            else:
                # For higher dimensions, we assume the input is flattened
                # and the cumulative sum is applied along the flattened dimension
                return cumsum_triton(x.view(-1), self.dim).view(x.shape)
        elif x.dtype == torch.bfloat16:
            # Convert to float32 for computation, then back to bfloat16
            x_float = x.to(torch.float32)
            y_float = cumsum_triton(x_float, self.dim)
            return y_float.to(torch.bfloat16)
        else:
            raise ValueError(f"Unsupported data type: {x.dtype}")