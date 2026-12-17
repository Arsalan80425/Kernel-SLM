import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication with scaling and residual addition
@triton.jit
def matmul_scale_add_kernel(
    x_ptr,  # Pointer to input tensor (batch_size, in_features)
    weight_ptr,  # Pointer to weight matrix (out_features, in_features)
    bias_ptr,  # Pointer to bias (out_features)
    output_ptr,  # Pointer to output tensor (batch_size, out_features)
    batch_size, in_features, out_features,
    scaling_factor,  # Scaling factor
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output
    pid = tl.program_id(axis=0)
    num_blocks = tl.num_programs(axis=0)
    block_size = tl.num_programs(axis=1)
    block_idx = pid // block_size
    block_in = pid % block_size

    # Compute the offset in the output
    offset = block_idx * BLOCK_SIZE
    # Compute the offset in the input
    input_offset = block_in * BLOCK_SIZE

    # Load input
    x = tl.load(x_ptr + input_offset, mask=input_offset + BLOCK_SIZE < in_features, padding_id=0)
    x = x * scaling_factor

    # Load weight
    weight = tl.load(weight_ptr, mask=(block_in + 1) * BLOCK_SIZE < in_features, padding_id=0)

    # Compute matrix multiplication
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(out_features):
        a = tl.load(weight_ptr + i * in_features + input_offset, mask=input_offset + BLOCK_SIZE < in_features, padding_id=0)
        acc += tl.dot(x, a)
    acc += tl.load(bias_ptr + block_idx, padding_id=0)

    # Store output
    tl.store(output_ptr + offset, acc, mask=offset + BLOCK_SIZE < batch_size)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scaling_factor = scaling_factor

        # Allocate bias
        self.bias = torch.nn.Parameter(torch.zeros(out_features, dtype=torch.float32))

    def forward(self, x):
        batch_size = x.shape[0]
        in_features = x.shape[1]
        out_features = self.out_features

        # Allocate output
        output = torch.empty((batch_size, out_features), dtype=x.dtype, device=x.device)

        # Launch Triton kernel
        num_blocks = (batch_size + 128 - 1) // 128
        grid = (num_blocks, 128)
        BLOCK_SIZE = 128
        matmul_scale_add_kernel[grid](x, self.weight, self.bias, output, batch_size, in_features, out_features, self.scaling_factor, BLOCK_SIZE)

        return output