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
    y_ptrs = y + cols
    out_ptrs = out + rows * n_cols + cols

    # Load x and y
    x_vals = tl.load(x_ptrs, mask=mask, other=0.0)
    y_vals = tl.load(y_ptrs, mask=cols < n_cols, other=0.0)

    # Compute matrix multiplication
    dot = tl.dot(x_vals, y_vals)
    # Apply Mish activation
    mish = dot * (tl.math.exp(dot) + 1.0) / (tl.math.exp(dot) + 1.0) * (dot + 3.0) / (tl.math.exp(dot) + 1.0)
    # Store result
    tl.store(out_ptrs, mish, mask=mask)

# Custom CUDA C++ kernel for matrix multiplication with Mish activation
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void mish_kernel(float* x, float* y, float* out, int n_elements, int n_cols, int n_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;

    float val = 0.0f;
    for (int col = 0; col < n_cols; ++col) {
        val += x[row * n_cols + col] * y[col];
    }
    val = val * (expf(val) + 1.0f) / (expf(val) + 1.0f) * (val + 3.0f) / (expf(val) + 1.0f);
    out[row] = val;
}
"""

# Load the CUDA C++ kernel
mish_cuda = load_inline(
    name="mish_cuda",
    cpp_sources=cpp_sources,
    functions=["mish_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Allocate output
        out = torch.empty_like(x)
        # Determine grid size
        n_rows = x.size(0)
        n_cols = x.size(1)
        # Launch CUDA kernel
        grid_size = (n_rows + 511) // 512  # 512 threads per block
        mish_cuda.mish_kernel(
            x.data_ptr(), 
            x.data_ptr(), 
            out.data_ptr(), 
            n_rows * n_cols, 
            n_cols, 
            n_rows,
            grid=grid_size, 
            block=(512, 1, 1)
        )
        # Cast output back to original dtype
        return out.to(x.dtype)