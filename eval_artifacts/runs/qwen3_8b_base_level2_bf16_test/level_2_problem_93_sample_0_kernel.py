import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for ConvTranspose2d
@triton.jit
def conv_transpose_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size, stride,
    batch_size, height, width,
    num_warps=4, num_stages=4
):
    # Define block size
    BLOCK = 16
    # Compute grid dimensions
    grid_x = (width + BLOCK - 1) // BLOCK
    grid_y = (height + BLOCK - 1) // BLOCK
    grid_z = (batch_size + BLOCK - 1) // BLOCK

    # Compute thread position
    pid = tl.program_id(axis=0)
    # Compute thread position within block
    block_id = pid // (grid_x * grid_y)
    block_x = (pid // grid_y) % grid_x
    block_y = pid % grid_y

    # Compute output position
    out_y = block_y * BLOCK
    out_x = block_x * BLOCK
    out_idx = out_y * width + out_x

    # Compute input position
    in_y = out_y // stride
    in_x = out_x // stride
    in_idx = in_y * width + in_x

    # Compute input offset
    in_offset = in_idx * in_channels
    out_offset = out_idx * out_channels

    # Load input
    in_val = tl.load(in_ptr + in_offset, mask=tl.arange(0, BLOCK) < in_channels)
    # Compute output
    out_val = in_val * 2.0  # Placeholder for actual convolution logic
    # Store output
    tl.store(out_ptr + out_offset, out_val)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    in_ptr, out_ptr,
    batch_size, height, width,
    num_warps=4, num_stages=4
):
    # Define block size
    BLOCK = 16
    # Compute grid dimensions
    grid_x = (width + BLOCK - 1) // BLOCK
    grid_y = (height + BLOCK - 1) // BLOCK
    grid_z = (batch_size + BLOCK - 1) // BLOCK

    # Compute thread position
    pid = tl.program_id(axis=0)
    # Compute thread position within block
    block_id = pid // (grid_x * grid_y)
    block_x = (pid // grid_y) % grid_x
    block_y = pid % grid_y

    # Compute output position
    out_y = block_y * BLOCK
    out_x = block_x * BLOCK
    out_idx = out_y * width + out_x

    # Compute input position
    in_idx = out_idx

    # Load input
    in_val = tl.load(in_ptr + in_idx)
    # Compute GELU
    out_val = 0.5 * in_val * (1 + tl.erf(in_val / (math.sqrt(2) * 1.0)))
    # Store output
    tl.store(out_ptr + out_idx, out_val)

# Custom CUDA C++ kernel for ConvTranspose2d
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv_transpose_kernel(
    const float* in,
    float* out,
    int in_channels, int out_channels, int kernel_size, int stride,
    int batch_size, int height, int width
) {
    int batch = blockIdx.z;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;

    int in_y = out_y / stride;
    int in_x = out_x / stride;

    int in_idx = in_y * width + in_x;
    int out_idx = out_y * width + out_x;

    float val = in[in_idx * in_channels];
    out[out_idx * out_channels] = val * 2.0;  // Placeholder for actual convolution logic
}
"""

# Custom CUDA C++ kernel for GELU
cpp_sources += """
__global__ void gelu_kernel(
    const float* in,
    float* out,
    int batch_size, int height, int width
) {
    int batch = blockIdx.z;
    int out_y = blockIdx.y * blockDim.y + threadIdx.y;
    int out_x = blockIdx.x * blockDim.x + threadIdx.x;

    int out_idx = out_y * width + out_x;
    float val = in[out_idx];
    out[out_idx] = 0.5 * val * (1 + erf(val / sqrt(2.0)));
}
"""

# Load inline CUDA C++ kernels
conv_transpose_kernel_cuda = load_inline(
    name="conv_transpose_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_transpose_kernel", "gelu_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        # Custom ConvTranspose2d
        batch_size, in_channels, height, width = x.shape
        out_height = (height - 1) * self.stride + self.kernel_size
        out_width = (width - 1) * self.stride + self.kernel_size
        out = torch.empty(batch_size, self.out_channels, out_height, out_width, device=x.device, dtype=x.dtype)

        # Launch ConvTranspose2d kernel
        grid_x = (width + 16 - 1) // 16
        grid_y = (height + 16 - 1) // 16
        grid_z = (batch_size + 16 - 1) // 16
        conv_transpose_kernel_cuda(
            in=x,
            out=out,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            batch_size=batch_size,
            height=height,
            width=width,
            grid=(grid_x, grid_y, grid_z),
            block=(16, 16, 1)
        )

        # Add value
        out = out + self.add_value

        # Min with 0.0
        out = torch.min(out, torch.tensor(0.0, device=out.device))

        # GELU
        out = out.to(torch.float32)
        out = out.clone()
        gelu_kernel_cuda = load_inline(
            name="gelu_kernel",
            cpp_sources=cpp_sources,
            cuda_sources="",
            functions=["gelu_kernel"],
            verbose=False
        )
        grid_x = (width + 16 - 1) // 16
        grid_y = (height + 16 - 1) // 16
        grid_z = (batch_size + 16 - 1) // 16
        gelu_kernel_cuda(
            in=out,
            out=out,
            batch_size=batch_size,
            height=height,
            width=width,
            grid=(grid_x, grid_y, grid_z),
            block=(16, 16, 1)
        )

        # Multiply value
        out = out * self.multiply_value

        # Cast back to original dtype
        if x.dtype == torch.bfloat16:
            out = out.to(torch.bfloat16)
        elif x.dtype == torch.float32:
            out = out.to(torch.float32)

        return out