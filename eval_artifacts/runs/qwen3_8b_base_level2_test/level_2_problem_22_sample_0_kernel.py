import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication and subsequent operations
@triton.jit
def matmul_and_ops_kernel(
    x_ptr, scale_factor, clamp_min, clamp_max, out_ptr,
    BLOCK_SIZE: tl.constexpr,
    N: tl.constexpr,  # input_size
    M: tl.constexpr,  # hidden_size
):
    # Compute the position within the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.where(block_end > M, M - block_start, BLOCK_SIZE)

    # Load the block of x
    x = tl.load(x_ptr + block_start + tl.arange(0, block_mask), mask=block_mask > 0, other=0.0)
    x = x * scale_factor
    x = x + x  # x = 2 * x * scale_factor
    x = tl.clamp(x, clamp_min, clamp_max)
    x = tl.logsumexp(x, axis=0)
    x = x * tl.mish(x)

    # Store the result
    tl.store(out_ptr + block_start, x, mask=block_mask > 0)

def matmul_and_ops_launcher(x, scale_factor, clamp_min, clamp_max, out):
    # Determine the block size
    BLOCK_SIZE = 128
    num_blocks = (x.shape[1] + BLOCK_SIZE - 1) // BLOCK_SIZE
    grid = (num_blocks,)
    matmul_and_ops_kernel[grid](
        x, scale_factor, clamp_min, clamp_max, out,
        BLOCK_SIZE,
        x.shape[1],  # N = input_size
        x.shape[0],  # M = batch_size
    )

# Custom CUDA C++ kernel for matrix multiplication and operations
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_functions.h>

__global__ void matmul_and_ops_kernel(
    const float* x, float scale_factor, float clamp_min, float clamp_max,
    float* out, int N, int M
) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < M; i += stride) {
        float val = x[i];
        val *= scale_factor;
        val += val;
        val = fminf(fmaxf(val, clamp_min), clamp_max);
        val = logf(val);
        val *= tanhf(val);
        out[i] = val;
    }
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="matmul_and_ops",
    cpp_sources=cpp_sources,
    functions=["matmul_and_ops_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        # Ensure input is of correct shape
        assert x.shape[1] == self.input_size, f"Input size mismatch: expected {self.input_size}, got {x.shape[1]}"
        batch_size = x.shape[0]
        out = torch.empty(batch_size, self.hidden_size, device=x.device, dtype=x.dtype)
        
        # Launch Triton kernel
        if x.dtype == torch.float32:
            matmul_and_ops_launcher(x, self.scale_factor, self.clamp_min, self.clamp_max, out)
        elif x.dtype == torch.bfloat16:
            # Convert to float32 for Triton kernel (Triton doesn't support BF16 directly)
            x_float = x.to(torch.float32)
            out_float = torch.empty(batch_size, self.hidden_size, device=x.device, dtype=torch.float32)
            matmul_and_ops_launcher(x_float, self.scale_factor, self.clamp_min, self.clamp_max, out_float)
            out = out_float.to(x.dtype)
        else:
            raise ValueError(f"Unsupported data type: {x.dtype}")
        
        return out