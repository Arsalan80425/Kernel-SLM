import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for RMSNorm
@triton.jit
def rmsnorm_kernel(
    x_ptr,  # pointer to input tensor
    scale_ptr,  # pointer to scale parameter
    output_ptr,  # pointer to output tensor
    n_elements,  # total number of elements
    eps,  # epsilon value
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the index
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < n_elements

    # Load input values
    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    x2 = x * x
    mean = tl.sum(x2, axis=0) / tl.sum(mask) + eps
    rms = tl.sqrt(mean)
    scale = tl.load(scale_ptr)
    output = x * scale / rms
    tl.store(output_ptr + idx, output, mask=mask)

# Custom RMSNorm layer using Triton
class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(1, num_features, 1, 1, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Compute the number of elements
        n_elements = x.numel()
        # Launch Triton kernel
        grid = (triton.cdiv(n_elements, 128),)
        rmsnorm_kernel[grid](x, self.scale, x, n_elements, self.eps, 128)
        return x