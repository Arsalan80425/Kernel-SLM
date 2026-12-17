import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Layer Normalization
@triton.jit
def layer_norm_kernel(
    x_ptr,  # pointer to input tensor
    mean_ptr,  # pointer to mean
    var_ptr,  # pointer to variance
    gamma_ptr,  # pointer to gamma (scale)
    beta_ptr,  # pointer to beta (shift)
    output_ptr,  # pointer to output tensor
    n_elements,  # total number of elements
    eps,  # epsilon for numerical stability
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the index
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    # Compute the offset
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # Load input
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # Compute mean
    mean = tl.sum(x, axis=0) / n_elements
    # Compute variance
    var = tl.sum(tl.square(x - mean), axis=0) / n_elements
    # Store mean and variance
    tl.store(mean_ptr, mean)
    tl.store(var_ptr, var)
    # Compute output
    x_hat = (x - mean) / tl.sqrt(var + eps)
    # Apply gamma and beta
    gamma = tl.load(gamma_ptr)
    beta = tl.load(beta_ptr)
    output = gamma * x_hat + beta
    # Store output
    tl.store(output_ptr + offsets, output, mask=mask)

# Custom LayerNorm implementation using Triton
class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super(ModelNew, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = 1e-5
        self.gamma = torch.nn.Parameter(torch.ones(*normalized_shape))
        self.beta = torch.nn.Parameter(torch.zeros(*normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous and of correct dtype
        x = x.contiguous()
        # Compute output shape
        output_shape = x.shape
        # Compute total number of elements
        n_elements = x.numel()
        # Allocate buffers for mean, variance, gamma, beta, and output
        mean = torch.empty(1, device=x.device, dtype=x.dtype)
        var = torch.empty(1, device=x.device, dtype=x.dtype)
        output = torch.empty_like(x)
        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        layer_norm_kernel[grid](
            x, mean, var, self.gamma, self.beta, output,
            n_elements, self.eps, 128
        )
        return output