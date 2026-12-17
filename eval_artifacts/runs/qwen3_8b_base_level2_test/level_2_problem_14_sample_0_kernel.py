import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(
    x, weight, out,
    x_stride, weight_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    x_block = tl.load(x + block_start, mask=block_end - block_start <= x_stride, padding=0)
    weight_block = tl.load(weight + block_start, mask=block_end - block_start <= weight_stride, padding=0)
    out_block = tl.dot(x_block, weight_block)
    tl.store(out + block_start, out_block)

# Triton kernel for division
@triton.jit
def div_kernel(
    x, out,
    x_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    x_block = tl.load(x + block_start, mask=block_end - block_start <= x_stride, padding=0)
    out_block = x_block / 2.0
    tl.store(out + block_start, out_block)

# Triton kernel for summation
@triton.jit
def sum_kernel(
    x, out,
    x_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    x_block = tl.load(x + block_start, mask=block_end - block_start <= x_stride, padding=0)
    out_block = tl.sum(x_block)
    tl.store(out + block_start, out_block)

# Triton kernel for scaling
@triton.jit
def scale_kernel(
    x, out,
    x_stride, out_stride,
    n_elements, BLOCK_SIZE: tl.constexpr, scaling_factor: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    x_block = tl.load(x + block_start, mask=block_end - block_start <= x_stride, padding=0)
    out_block = x_block * scaling_factor
    tl.store(out + block_start, out_block)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.scaling_factor = scaling_factor
        self.weight = torch.randn(hidden_size, input_size, device='cuda', dtype=torch.float32)

    def forward(self, x):
        # Ensure input is on the correct device and dtype
        x = x.to(device='cuda', dtype=torch.float32)
        batch_size = x.shape[0]
        output_size = self.hidden_size

        # Allocate output tensor
        out = torch.empty(batch_size, output_size, device='cuda', dtype=torch.float32)

        # Matrix multiplication
        BLOCK_SIZE = 128
        grid = (triton.cdiv(self.input_size, BLOCK_SIZE),)
        matmul_kernel[grid](
            x, self.weight, out,
            x.stride(1), self.weight.stride(1), out.stride(1),
            self.input_size, BLOCK_SIZE
        )

        # Division
        grid = (triton.cdiv(output_size, BLOCK_SIZE),)
        div_kernel[grid](
            out, out,
            out.stride(1), out.stride(1),
            output_size, BLOCK_SIZE
        )

        # Summation
        grid = (triton.cdiv(output_size, BLOCK_SIZE),)
        sum_kernel[grid](
            out, out,
            out.stride(1), out.stride(1),
            output_size, BLOCK_SIZE
        )

        # Scaling
        grid = (triton.cdiv(output_size, BLOCK_SIZE),)
        scale_kernel[grid](
            out, out,
            out.stride(1), out.stride(1),
            output_size, BLOCK_SIZE, self.scaling_factor
        )

        return out