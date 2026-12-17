import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Instance Normalization
@triton.jit
def instance_norm_kernel(
    input_ptr,  # pointer to input tensor
    output_ptr,  # pointer to output tensor
    mean_ptr,  # pointer to mean buffer
    var_ptr,  # pointer to variance buffer
    gamma_ptr,  # pointer to gamma (scale) buffer
    beta_ptr,  # pointer to beta (shift) buffer
    num_features,  # number of features
    batch_size,  # batch size
    height,  # height of input
    width,  # width of input
    stride_input,  # input stride
    stride_output,  # output stride
    stride_mean,  # mean stride
    stride_var,  # variance stride
    stride_gamma,  # gamma stride
    stride_beta,  # beta stride
    eps,  # epsilon for numerical stability
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the input tensor
    pid = tl.program_id(axis=0)
    num_elements = batch_size * num_features * height * width
    num_blocks = tl.num_programs(axis=0)
    block_size = tl.num_programs(axis=0) * tl.num_programs(axis=1) * tl.num_programs(axis=2)
    block_idx = pid // block_size
    block_idx = block_idx % num_blocks
    block_idx = block_idx % (batch_size * num_features)
    batch_idx = block_idx // (num_features)
    feature_idx = block_idx % num_features
    # Compute the offset in the input tensor
    offset = batch_idx * stride_input + feature_idx * stride_input + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_elements
    # Load input values
    input_vals = tl.load(input_ptr + offset, mask=mask, other=0.0)
    # Compute mean and variance
    mean = tl.sum(input_vals) / tl.numel(input_vals)
    var = tl.sum(tl.square(input_vals - mean)) / tl.numel(input_vals)
    # Store mean and variance
    tl.store(mean_ptr + feature_idx, mean)
    tl.store(var_ptr + feature_idx, var)
    # Compute normalized values
    inv_std = 1.0 / tl.sqrt(var + eps)
    # Load gamma and beta
    gamma = tl.load(gamma_ptr + feature_idx, other=1.0)
    beta = tl.load(beta_ptr + feature_idx, other=0.0)
    # Normalize and scale
    normalized = (input_vals - mean) * inv_std
    output_vals = normalized * gamma + beta
    # Store output values
    output_offset = batch_idx * stride_output + feature_idx * stride_output + tl.arange(0, BLOCK_SIZE)
    tl.store(output_ptr + output_offset, output_vals, mask=mask)

# Custom InstanceNorm implementation using Triton
class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = 1e-5
        self.gamma = torch.nn.Parameter(torch.ones(num_features, dtype=torch.bfloat16))
        self.beta = torch.nn.Parameter(torch.zeros(num_features, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        batch_size, num_features, height, width = x.shape
        # Allocate buffers for mean and variance
        mean = torch.zeros(num_features, dtype=torch.bfloat16, device=x.device)
        var = torch.zeros(num_features, dtype=torch.bfloat16, device=x.device)
        # Launch Triton kernel
        grid = (num_features, 1, 1)
        instance_norm_kernel[grid](
            x,
            x,
            mean,
            var,
            self.gamma,
            self.beta,
            num_features,
            batch_size,
            height,
            width,
            x.stride(0),
            x.stride(0),
            mean.stride(0),
            var.stride(0),
            self.gamma.stride(0),
            self.beta.stride(0),
            self.eps,
            BLOCK_SIZE=128,
        )
        return x