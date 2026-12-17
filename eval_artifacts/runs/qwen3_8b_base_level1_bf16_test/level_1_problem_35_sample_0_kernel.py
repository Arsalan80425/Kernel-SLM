import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Group Normalization
@triton.jit
def group_norm_kernel(
    input_ptr,  # pointer to input tensor
    gamma_ptr,  # pointer to gamma (scale)
    beta_ptr,   # pointer to beta (shift)
    output_ptr, # pointer to output tensor
    num_features,  # number of features
    num_groups,    # number of groups
    batch_size,    # batch size
    height,        # height of input
    width,         # width of input
    stride_input,  # input stride
    stride_output, # output stride
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_features * batch_size * height * width

    # Load input values
    input_vals = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input_vals = input_vals.to(tl.float32)

    # Reshape input to (batch, groups, channels_per_group, height, width)
    batch_idx = (offset // (num_groups * (num_features // num_groups) * height * width))
    group_idx = ((offset // ((num_features // num_groups) * height * width)) % num_groups)
    ch_idx = (offset // (height * width)) % (num_features // num_groups)
    h_idx = (offset // width) % height
    w_idx = offset % width

    # Compute mean and variance per group
    mean = tl.sum(input_vals) / (num_groups * height * width)
    var = tl.sum((input_vals - mean) * (input_vals - mean)) / (num_groups * height * width)

    # Normalize
    normalized = (input_vals - mean) / tl.sqrt(var + 1e-5)

    # Apply gamma and beta
    gamma = tl.load(gamma_ptr + group_idx, mask=group_idx < num_groups, other=1.0)
    beta = tl.load(beta_ptr + group_idx, mask=group_idx < num_groups, other=0.0)

    output_vals = gamma * normalized + beta

    # Store output
    tl.store(output_ptr + offset, output_vals, mask=mask)

# Custom GroupNorm implementation using Triton
class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.groups = num_groups
        self.channels_per_group = num_features // num_groups

        # Initialize gamma and beta
        self.gamma = nn.Parameter(torch.ones(num_groups, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(num_groups, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        batch_size, num_features, height, width = x.shape
        assert num_features == self.num_features, "Number of features must match"

        # Allocate output
        output = torch.empty_like(x)

        # Launch Triton kernel
        num_warps = 4
        num_blocks = (num_features * batch_size * height * width + BLOCK_SIZE - 1) // BLOCK_SIZE
        group_norm_kernel[(num_blocks,)](
            x.data_ptr(),
            self.gamma.data_ptr(),
            self.beta.data_ptr(),
            output.data_ptr(),
            self.num_features,
            self.num_groups,
            batch_size,
            height,
            width,
            x.stride(0),
            output.stride(0),
            BLOCK_SIZE
        )

        return output.to(x.dtype)