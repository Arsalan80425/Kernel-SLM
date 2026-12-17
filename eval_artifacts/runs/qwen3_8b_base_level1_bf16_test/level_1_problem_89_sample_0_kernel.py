import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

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

# Custom CUDA C++ kernel for cumulative sum (fallback for higher dimensions)
cpp_sources = """
#include <cuda_runtime.h>
#include <vector>

__global__ void cumsum_kernel_cuda(float* x, float* y, int n_elements, int dim) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n_elements) return;

    if (dim == 0) {
        y[idx] = x[idx];
        for (int i = 1; i < n_elements; ++i) {
            y[i] = x[i] + y[i - 1];
        }
    } else if (dim == 1) {
        y[idx] = x[idx];
        for (int i = 1; i < n_elements; ++i) {
            y[i] = x[i] + y[i - 1];
        }
    } else {
        y[idx] = x[idx];
        for (int i = 1; i < n_elements; ++i) {
            y[i] = x[i] + y[i - 1];
        }
    }
}
"""

# Load the CUDA C++ kernel
cumsum_cuda = load_inline(
    name="cumsum_cuda",
    cpp_sources=cpp_sources,
    functions=["cumsum_kernel_cuda"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Create output tensor
        y = torch.empty_like(x)
        # Determine the number of elements
        n_elements = x.numel()
        # Determine the block size
        block_size = 1024
        # Launch Triton kernel
        grid = (n_elements + block_size - 1) // block_size
        cumsum_kernel[grid, block_size](x, y, n_elements, self.dim, block_size)
        # Convert back to original dtype
        return y.to(x.dtype)