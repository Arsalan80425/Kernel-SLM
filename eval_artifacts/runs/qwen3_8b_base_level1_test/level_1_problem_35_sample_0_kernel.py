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
    stride,        # input stride
    group_size,    # number of features per group
    eps,           # epsilon for numerical stability
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_features * batch_size * height * width

    # Load input values
    input_vals = tl.load(input_ptr + offset, mask=mask, other=0.0)
    input_vals = input_vals.reshape(batch_size, height, width, group_size)

    # Compute mean and variance per group
    mean = tl.sum(input_vals, axis=[1, 2, 3]) / (height * width * group_size)
    var = tl.sum((input_vals - mean[None, None, None, :]) ** 2, axis=[1, 2, 3]) / (height * width * group_size)

    # Normalize
    normalized = (input_vals - mean[None, None, None, :]) / tl.sqrt(var[None, None, None, :] + eps)

    # Apply gamma and beta
    gamma = tl.load(gamma_ptr + offset, mask=mask, other=0.0)
    beta = tl.load(beta_ptr + offset, mask=mask, other=0.0)
    output_vals = gamma[None, None, None, :] * normalized + beta[None, None, None, :]

    # Store output
    output_vals = output_vals.reshape(-1)
    tl.store(output_ptr + offset, output_vals, mask=mask)

# Custom GroupNorm implementation using Triton
class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        self.group_size = num_features // num_groups
        self.eps = 1e-5

        # Initialize gamma and beta
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is 4D (batch, channels, height, width)
        assert len(x.shape) == 4, "Input must be 4D (batch, channels, height, width)"
        batch_size, channels, height, width = x.shape

        # Ensure group size is valid
        assert channels % self.num_groups == 0, "Number of features must be divisible by number of groups"

        # Allocate output
        output = torch.empty_like(x)

        # Launch Triton kernel
        grid = (triton.cdiv(channels, 128),)
        group_norm_kernel[grid](
            x,
            self.gamma,
            self.beta,
            output,
            self.num_features,
            self.num_groups,
            batch_size,
            height,
            width,
            x.stride(1),
            self.group_size,
            self.eps,
            128
        )

        return output