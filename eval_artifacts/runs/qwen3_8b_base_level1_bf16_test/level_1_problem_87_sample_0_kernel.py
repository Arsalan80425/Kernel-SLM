import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for pointwise 2D convolution (1x1 kernel)
@triton.jit
def pointwise_conv_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels,
    height, width,
    stride_h, stride_w,
    num_batches,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    dtype_in: tl.constexpr,
    dtype_out: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < num_batches * height * width

    # Load input data
    in_data = tl.load(in_ptr + offset, mask=mask, dtype=dtype_in)
    # Convert to FP32 for accumulation
    in_data = tl.cast(in_data, tl.float32)

    # Apply weights (1x1 kernel, so just reshape and multiply)
    # Assume weights are stored in a flat buffer (in_channels x out_channels)
    # We'll use a simple weight matrix for this example
    # In practice, weights would be loaded from a buffer
    # For this example, we'll use a dummy weight matrix
    # This is a placeholder and should be replaced with actual weight loading
    weight = tl.load(tl.math.as_float32_ptr(0), shape=(in_channels, out_channels))
    out_data = tl.dot(in_data, weight)

    # Convert back to output dtype
    out_data = tl.cast(out_data, dtype_out)
    tl.store(out_ptr + offset, out_data, mask=mask)

# Triton kernel launcher
def pointwise_conv_launcher(
    in_tensor: torch.Tensor,
    out_tensor: torch.Tensor,
    in_channels: int,
    out_channels: int,
    height: int,
    width: int,
    num_batches: int,
    BLOCK_SIZE: int = 1024,
    GROUP_SIZE: int = 1
):
    # Ensure output tensor is of the same shape
    assert out_tensor.shape == in_tensor.shape, "Output tensor shape must match input tensor shape"
    
    # Launch the kernel
    grid = (num_batches * height * width + BLOCK_SIZE - 1) // BLOCK_SIZE
    pointwise_conv_kernel[grid, 1](
        in_tensor,
        out_tensor,
        in_channels,
        out_channels,
        height,
        width,
        1, 1,
        num_batches,
        BLOCK_SIZE,
        GROUP_SIZE,
        in_tensor.dtype,
        out_tensor.dtype
    )

# Custom model using Triton kernel
class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bias = bias
        # Initialize weights (1x1 kernel, so just reshape)
        self.weight = nn.Parameter(torch.randn(in_channels, out_channels, dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels, dtype=torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is of correct shape
        assert x.dim() == 4, "Input tensor must be 4D (batch, channels, height, width)"
        batch_size, in_channels, height, width = x.shape
        assert in_channels == self.in_channels, "Input channels must match"
        out_channels = self.out_channels
        num_batches = batch_size

        # Initialize output tensor
        out = torch.empty_like(x, dtype=x.dtype)

        # Launch the Triton kernel
        pointwise_conv_launcher(
            x,
            out,
            in_channels,
            out_channels,
            height,
            width,
            num_batches
        )

        # Apply bias if needed
        if self.bias is not None:
            out = out + self.bias.view(1, out_channels, 1, 1)

        return out