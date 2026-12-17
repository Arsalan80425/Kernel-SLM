import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for argmin
@triton.jit
def argmin_kernel(x, out, n_elements, dim, stride_x, stride_out, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = block_start < n_elements

    # Load data
    x_block = tl.load(x + block_start, mask=mask, other=tl.max_value(tl.float32))
    idx_block = tl.arange(0, BLOCK_SIZE)
    idx_block = idx_block + block_start

    # Find min in block
    min_val = tl.min(x_block, axis=0)
    min_idx = tl.where(x_block == min_val, idx_block, tl.max_value(tl.int32))

    # Write result
    tl.store(out + pid, min_idx[0], mask=pid < n_elements)

def argmin_launcher(x, dim, out):
    n_elements = x.shape[dim]
    n_blocks = (n_elements + triton.cdiv(BLOCK_SIZE, 1)) // 1
    argmin_kernel[(n_blocks,)](x, out, n_elements, dim, x.stride(dim), out.stride(0), BLOCK_SIZE=1024)

# Custom CUDA C++ kernel for argmin
cpp_sources = """
#include <cuda_runtime.h>
#include <stdio.h>

__global__ void argmin_kernel(float* x, int* out, int n_elements, int dim, int stride_x, int stride_out) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int n_blocks = (n_elements + blockDim.x - 1) / blockDim.x;
    int n_elements_per_block = blockDim.x;

    for (int i = tid; i < n_elements; i += blockDim.x * n_blocks) {
        float min_val = FLT_MAX;
        int min_idx = -1;
        for (int j = 0; j < n_elements_per_block; j++) {
            int idx = i + j;
            if (idx < n_elements) {
                float val = x[idx];
                if (val < min_val) {
                    min_val = val;
                    min_idx = idx;
                }
            }
        }
        if (min_idx != -1) {
            out[tid] = min_idx;
        }
    }
}
"""

# Load the CUDA C++ kernel
argmin_cuda = load_inline(
    name="argmin_cuda",
    cpp_sources=cpp_sources,
    functions=["argmin_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is on the correct device and dtype
        x = x.contiguous()
        batch_size = x.size(0)
        output_size = x.size(0) if self.dim == 0 else x.size(1) if self.dim == 1 else x.size(2)
        out = torch.empty(output_size, dtype=torch.int64, device=x.device)

        # Launch the appropriate kernel based on device
        if x.device.type == 'cuda':
            # Use CUDA C++ kernel
            argmin_cuda.argmin_kernel(
                x, out, x.numel(), self.dim, x.stride(self.dim), out.stride(0)
            )
        else:
            # Use Triton kernel (fallback for CPU or if CUDA is not available)
            n_elements = x.shape[self.dim]
            n_blocks = (n_elements + 1024 - 1) // 1024
            argmin_launcher(x, self.dim, out)

        return out