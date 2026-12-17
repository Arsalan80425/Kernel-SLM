import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(
    x, weight, out,
    x_stride, weight_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_size = tl.min(BLOCK_SIZE, n_elements - block_start)
    x_block = tl.load(x + block_start, mask=block_size < BLOCK_SIZE, padding=0)
    weight_block = tl.load(weight + block_start, mask=block_size < BLOCK_SIZE, padding=0)
    out_block = tl.dot(x_block, weight_block)
    tl.store(out + block_start, out_block)

# Triton kernel for division
@triton.jit
def div_kernel(
    x, out,
    x_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_size = tl.min(BLOCK_SIZE, n_elements - block_start)
    x_block = tl.load(x + block_start, mask=block_size < BLOCK_SIZE, padding=0)
    out_block = x_block / 2.0
    tl.store(out + block_start, out_block)

# Triton kernel for summation
@triton.jit
def sum_kernel(
    x, out,
    x_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_size = tl.min(BLOCK_SIZE, n_elements - block_start)
    x_block = tl.load(x + block_start, mask=block_size < BLOCK_SIZE, padding=0)
    out_block = tl.sum(x_block)
    tl.store(out + block_start, out_block)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    x, out,
    x_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_size = tl.min(BLOCK_SIZE, n_elements - block_start)
    x_block = tl.load(x + block_start, mask=block_size < BLOCK_SIZE, padding=0)
    out_block = x_block * scaling_factor
    tl.store(out + block_start, out_block)

# Custom CUDA C++ kernel for matrix multiplication
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void matmul_kernel(
    const half* x, const half* weight, half* out,
    int x_stride, int weight_stride, int out_stride,
    int n_elements)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int n = n_elements;
    while (tid < n) {
        int i = tid;
        float sum = 0.0f;
        for (int j = 0; j < n; j++) {
            sum += __half2float(x[i * x_stride + j]) * __half2float(weight[i * weight_stride + j]);
        }
        out[i * out_stride] = __float2half(sum);
        tid += blockDim.x * gridDim.x;
    }
}
"""

# Load the CUDA C++ kernel
matmul_cuda = load_inline(
    name="matmul_cuda",
    cpp_sources=cpp_sources,
    functions=["matmul_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.scaling_factor = scaling_factor
        self.weight = torch.randn(hidden_size, input_size, dtype=torch.bfloat16)

    def forward(self, x):
        # Ensure input is bfloat16
        x = x.to(torch.bfloat16)
        batch_size = x.shape[0]
        output_size = self.hidden_size

        # Allocate output tensor
        out = torch.empty(batch_size, output_size, dtype=torch.bfloat16, device=x.device)

        # Matrix multiplication (x @ weight.T)
        # Use Triton kernel for matrix multiplication
        n_elements = self.input_size
        BLOCK_SIZE = 128
        grid = (tl.cdiv(n_elements, BLOCK_SIZE),)
        matmul_kernel[grid](
            x, self.weight, out,
            x.stride(1), self.weight.stride(1), out.stride(1),
            n_elements, BLOCK_SIZE
        )

        # Division by 2
        div_kernel[grid](
            out, out,
            out.stride(1), out.stride(1),
            n_elements, BLOCK_SIZE
        )

        # Sum over the input dimension
        sum_kernel[grid](
            out, out,
            out.stride(1), out.stride(1),
            n_elements, BLOCK_SIZE
        )

        # Scale by scaling_factor
        scale_kernel[grid](
            out, out,
            out.stride(1), out.stride(1),
            n_elements, BLOCK_SIZE
        )

        return out