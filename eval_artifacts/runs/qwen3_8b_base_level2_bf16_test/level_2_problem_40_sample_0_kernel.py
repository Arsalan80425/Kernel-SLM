import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication and residual addition
@triton.jit
def matmul_residual_kernel(
    x_ptr,  # pointer to input tensor (shape: (batch, in_features))
    weight_ptr,  # pointer to weight matrix (shape: (out_features, in_features))
    bias_ptr,  # pointer to bias (shape: (out_features,))
    scaling_factor,
    output_ptr,  # pointer to output tensor (shape: (batch, out_features))
    batch_size,
    in_features,
    out_features,
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output matrix
    pid = tl.program_id(0)
    num_blocks = tl.num_programs(0)
    block_size = tl.num_programs(0) * BLOCK_SIZE
    output_idx = pid * block_size + tl.arange(0, BLOCK_SIZE)
    output_mask = output_idx < batch_size * out_features

    # Load input and weight
    x = tl.load(x_ptr + output_idx, mask=output_mask, other=0.0)
    weight = tl.load(weight_ptr + output_idx, mask=output_mask, other=0.0)

    # Compute matrix multiplication
    x = x * weight
    x = tl.sum(x, axis=1)

    # Add bias
    if bias_ptr is not None:
        bias = tl.load(bias_ptr, mask=output_mask, other=0.0)
        x += bias

    # Apply scaling factor
    x *= scaling_factor

    # Add residual
    residual = tl.load(x_ptr + output_idx, mask=output_mask, other=0.0)
    x += residual

    # Store output
    tl.store(output_ptr + output_idx, x, mask=output_mask)

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scaling_factor = scaling_factor
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16))
        self.register_buffer('bias', self.bias)

    def forward(self, x):
        # Ensure input is bfloat16
        x = x.to(torch.bfloat16)
        batch_size = x.shape[0]
        in_features = x.shape[1]
        out_features = self.out_features

        # Allocate output
        output = torch.empty(batch_size, out_features, dtype=torch.bfloat16, device=x.device)

        # Launch Triton kernel
        grid = (triton.cdiv(batch_size * out_features, 128),)
        matmul_residual_kernel[grid](
            x,
            self.weight,
            self.bias if self.bias is not None else None,
            self.scaling_factor,
            output,
            batch_size,
            in_features,
            out_features,
            128
        )

        return output