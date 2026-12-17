import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for RMS Normalization
@triton.jit
def rms_norm_kernel(
    x_ptr,  # pointer to input tensor
    y_ptr,  # pointer to output tensor
    num_features,  # number of features
    eps,  # epsilon value
    stride_x,  # stride of input tensor
    stride_y,  # stride of output tensor
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the index in the feature dimension
    pid = tl.program_id(0)
    # Compute the index in the batch dimension
    batch_idx = pid // (num_features // BLOCK_SIZE)
    # Compute the index in the feature dimension
    feature_idx = pid % (num_features // BLOCK_SIZE) * BLOCK_SIZE
    # Compute the offset in the input tensor
    offset = batch_idx * stride_x + feature_idx
    # Load the input values
    x = tl.load(x_ptr + offset, mask=feature_idx + BLOCK_SIZE < num_features, other=0.0)
    # Compute the mean of x^2
    x_squared = x * x
    mean = tl.sum(x_squared) / BLOCK_SIZE
    # Compute the RMS
    rms = tl.sqrt(mean + eps)
    # Normalize the input
    y = x / rms
    # Store the result
    tl.store(y_ptr + offset, y)

# Custom RMSNorm layer using Triton
class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is contiguous and of correct dtype
        x = x.contiguous()
        # Allocate output tensor
        y = torch.empty_like(x)
        # Compute grid size
        grid = (self.num_features + 128) // 128  # 128 is the block size
        # Launch Triton kernel
        rms_norm_kernel[grid, 128](x, y, self.num_features, self.eps, x.stride(1), y.stride(1), 128)
        return y