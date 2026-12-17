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
    normalized_shape,  # shape of the input tensor
    eps,  # epsilon for numerical stability
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the index
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_size = tl.math.minimum(BLOCK_SIZE, normalized_shape[1] * normalized_shape[2] * normalized_shape[3])
    block_end = block_start + block_size
    # Compute the offset in the input tensor
    offset = block_start + tl.arange(0, block_size)
    # Load input values
    x = tl.load(x_ptr + offset, mask=offset < normalized_shape[1] * normalized_shape[2] * normalized_shape[3], other=0.0)
    # Compute mean
    mean = tl.sum(x, axis=0) / block_size
    # Compute variance
    var = tl.sum(tl.square(x - mean), axis=0) / block_size
    # Store mean and variance
    tl.store(mean_ptr + pid, mean)
    tl.store(var_ptr + pid, var)
    # Compute output
    x_hat = (x - mean) / tl.sqrt(var + eps)
    # Apply gamma and beta
    gamma = tl.load(gamma_ptr + pid)
    beta = tl.load(beta_ptr + pid)
    output = gamma * x_hat + beta
    # Store output
    tl.store(output_ptr + offset, output)

# Custom LayerNorm implementation using Triton
class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super(ModelNew, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = 1e-5
        self.gamma = nn.Parameter(torch.ones(*normalized_shape, dtype=torch.bfloat16))
        self.beta = nn.Parameter(torch.zeros(*normalized_shape, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Compute mean and variance
        num_elements = self.normalized_shape[1] * self.normalized_shape[2] * self.normalized_shape[3]
        num_blocks = (num_elements + 128 - 1) // 128  # 128 is the block size
        mean = torch.zeros(num_blocks, dtype=torch.float32, device=x.device)
        var = torch.zeros(num_blocks, dtype=torch.float32, device=x.device)
        # Launch kernel
        grid = (num_blocks,)
        layer_norm_kernel[grid](
            x,
            mean,
            var,
            self.gamma,
            self.beta,
            x,
            torch.tensor(self.normalized_shape, device=x.device),
            torch.tensor(self.eps, device=x.device),
            BLOCK_SIZE=128
        )
        # Cast output back to BF16
        return x.to(torch.bfloat16)