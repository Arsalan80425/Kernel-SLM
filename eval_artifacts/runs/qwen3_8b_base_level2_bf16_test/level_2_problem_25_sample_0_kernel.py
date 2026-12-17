import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for convolution
@triton.jit
def conv_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels, kernel_size,
    height, width,
    stride, padding,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset in the output
    out_h = block_start
    out_w = 0
    out_idx = out_w + out_h * width

    # Compute the offset in the input
    in_h = out_h * stride - padding
    in_w = out_w * stride - padding
    in_idx = in_w + in_h * width

    # Load input data
    in_data = tl.load(in_ptr + in_idx, mask=block_mask, other=0.0)
    in_data = tl.reshape(in_data, (BLOCK_SIZE,))

    # Apply convolution
    out_data = tl.sum(in_data * tl.arange(0, kernel_size), axis=1)
    out_data = tl.reshape(out_data, (BLOCK_SIZE,))

    # Store output data
    tl.store(out_ptr + out_idx, out_data, mask=block_mask)

# Triton kernel for min operation
@triton.jit
def min_kernel(
    in_ptr, out_ptr,
    height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset in the input
    in_idx = block_start + tl.arange(0, BLOCK_SIZE)
    in_data = tl.load(in_ptr + in_idx, mask=block_mask, other=0.0)
    in_data = tl.reshape(in_data, (BLOCK_SIZE,))

    # Compute the minimum
    min_val = tl.reduce(in_data, axis=0, reduction=tl.min)
    min_val = tl.reshape(min_val, (BLOCK_SIZE,))

    # Store output data
    tl.store(out_ptr + block_start, min_val, mask=block_mask)

# Triton kernel for tanh
@triton.jit
def tanh_kernel(
    in_ptr, out_ptr,
    height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position within the block
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    block_mask = tl.arange(0, BLOCK_SIZE) < height

    # Compute the offset in the input
    in_idx = block_start + tl.arange(0, BLOCK_SIZE)
    in_data = tl.load(in_ptr + in_idx, mask=block_mask, other=0.0)
    in_data = tl.reshape(in_data, (BLOCK_SIZE,))

    # Compute tanh
    tanh_data = (2.0 * in_data) / (1.0 + tl.exp(-2.0 * in_data))
    tanh_data = tl.reshape(tanh_data, (BLOCK_SIZE,))

    # Store output data
    tl.store(out_ptr + block_start, tanh_data, mask=block_mask)

# Custom CUDA C++ kernel for convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void conv_kernel(
    const half* in, half* out,
    int in_channels, int out_channels, int kernel_size,
    int height, int width,
    int stride, int padding
) {
    int block_id = blockIdx.x;
    int block_start = block_id * blockDim.x;
    int block_end = block_start + blockDim.x;
    int block_mask = threadIdx.x < height;

    int out_h = block_start;
    int out_w = 0;
    int out_idx = out_w + out_h * width;

    int in_h = out_h * stride - padding;
    int in_w = out_w * stride - padding;
    int in_idx = in_w + in_h * width;

    half4 in_data;
    in_data.x = in[in_idx];
    in_data.y = in[in_idx + 1];
    in_data.z = in[in_idx + 2];
    in_data.w = in[in_idx + 3];

    half4 out_data;
    out_data.x = in_data.x * 0.5f + in_data.y * 0.5f;
    out_data.y = in_data.z * 0.5f + in_data.w * 0.5f;
    out_data.z = in_data.x * 0.5f + in_data.z * 0.5f;
    out_data.w = in_data.y * 0.5f + in_data.w * 0.5f;

    out[out_idx] = out_data.x;
    out[out_idx + 1] = out_data.y;
    out[out_idx + 2] = out_data.z;
    out[out_idx + 3] = out_data.w;
}
"""

# Custom CUDA C++ kernel for min operation
cpp_sources += """
__global__ void min_kernel(
    const half* in, half* out,
    int height, int width
) {
    int block_id = blockIdx.x;
    int block_start = block_id * blockDim.x;
    int block_end = block_start + blockDim.x;
    int block_mask = threadIdx.x < height;

    int in_idx = block_start + threadIdx.x;
    half in_data = in[in_idx];
    half min_val = in_data;

    if (threadIdx.x < height) {
        min_val = in_data;
        for (int i = 1; i < height; i++) {
            min_val = fminf(min_val, in[block_start + i]);
        }
    }

    out[block_start] = min_val;
}
"""

# Custom CUDA C++ kernel for tanh
cpp_sources += """
__global__ void tanh_kernel(
    const half* in, half* out,
    int height, int width
) {
    int block_id = blockIdx.x;
    int block_start = block_id * blockDim.x;
    int block_end = block_start + blockDim.x;
    int block_mask = threadIdx.x < height;

    int in_idx = block_start + threadIdx.x;
    half in_data = in[in_idx];
    half tanh_data = (2.0f * in_data) / (1.0f + __expf(-2.0f * in_data));

    out[block_start] = tanh_data;
}
"""

# Load the CUDA C++ kernels
conv_kernel_cuda = load_inline(
    name="conv_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["conv_kernel", "min_kernel", "tanh_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 0

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        
        # Allocate output tensor
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        out = torch.empty(batch_size, out_channels, out_height, out_width, device=x.device, dtype=x.dtype)

        # Launch convolution kernel
        grid = (out_height, )
        conv_kernel_cuda(
            in=x.contiguous().view(-1),
            out=out.contiguous().view(-1),
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self.kernel_size,
            height=out_height,
            width=out_width,
            stride=self.stride,
            padding=self.padding,
            grid=grid,
            block=(128, 1, 1)
        )

        # Apply min operation
        out = out.to(torch.float32)
        out = out.reshape(batch_size, out_channels, -1)
        out = out.min(dim=2, keepdim=True)[0]
        out = out.reshape(batch_size, out_channels, out_height, out_width)

        # Apply tanh
        out = out.to(torch.bfloat16)
        out = out.to(torch.float32)
        out = torch.nn.functional.tanh(out)
        out = out.to(x.dtype)

        return out