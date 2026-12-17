import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication with Mish activation
@triton.jit
def mish_kernel(x, y, out, n_elements, n_cols, n_rows, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    rows = pid * BLOCK_SIZE + cols
    mask = rows < n_rows
    x_ptrs = x + rows * n_cols + cols
    y_ptrs = y + cols * n_rows
    out_ptrs = out + rows * n_cols + cols

    # Load x and y
    x_vals = tl.load(x_ptrs, mask=mask, other=0.0)
    y_vals = tl.load(y_ptrs, mask=cols < n_cols, other=0.0)

    # Compute matrix multiplication
    dot = tl.dot(x_vals, y_vals)
    # Apply Mish activation: x * tanh(ln(1 + exp(x)))
    # Approximation: x * (x + 2) * (x + 1) / (x + 3) for x >= 0
    # For simplicity, use the original Mish formula
    x_mish = dot
    x_mish = x_mish * (tl.exp(x_mish) + 1.0).log()  # ln(1 + exp(x))
    x_mish = x_mish * tl.tanh(x_mish)  # x * tanh(ln(1 + exp(x)))

    # Store result
    tl.store(out_ptrs, x_mish, mask=mask)

# Custom CUDA C++ kernel for matrix multiplication with Mish activation
cpp_sources = """
#include <cuda_runtime.h>
#include <math_functions.h>

__global__ void mish_kernel(float* x, float* y, float* out, int n_elements, int n_cols, int n_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;

    float val = 0.0f;
    for (int col = 0; col < n_cols; ++col) {
        val += x[row * n_cols + col] * y[col * n_rows + row];
    }

    // Apply Mish activation
    float x_mish = val;
    x_mish = x_mish * log(1.0f + exp(x_mish));
    x_mish = x_mish * tanh(x_mish);

    out[row] = x_mish;
}
"""

# Load the CUDA C++ kernel
mish_cuda = load_inline(
    name="mish_cuda",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["mish_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # Ensure input is contiguous and of correct type
        x = x.contiguous()
        if x.dtype == torch.bfloat16:
            x = x.to(torch.float32)
        elif x.dtype == torch.float16:
            x = x.to(torch.float32)

        # Allocate output
        out = torch.empty_like(x)

        # Launch Triton kernel
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        n_elements = n_rows * n_cols
        grid = (n_rows + 128 - 1) // 128
        mish_kernel[grid, 128](x, x, out, n_elements, n_cols, n_rows)

        # Convert back to original dtype if needed
        if x.dtype == torch.bfloat16:
            out = out.to(torch.bfloat16)
        elif x.dtype == torch.float16:
            out = out.to(torch.float16)

        return out