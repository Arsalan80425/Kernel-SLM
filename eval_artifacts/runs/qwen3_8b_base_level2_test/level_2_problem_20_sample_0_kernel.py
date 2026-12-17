import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 3D transposed convolution
@triton.jit
def conv_transpose_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels,
    kernel_size, stride, padding, output_padding,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width

    # Compute the output indices
    out_z = z + output_padding
    out_y = y + output_padding
    out_x = x + output_padding

    # Compute the input indices
    in_z = tl.where(out_z < 0, 0, out_z)
    in_y = tl.where(out_y < 0, 0, out_y)
    in_x = tl.where(out_x < 0, 0, out_x)

    # Compute the input indices for each kernel position
    kernel_z = tl.arange(0, kernel_size)
    kernel_y = tl.arange(0, kernel_size)
    kernel_x = tl.arange(0, kernel_size)

    # Compute the input indices for each kernel position
    in_z = in_z - kernel_z
    in_y = in_y - kernel_y
    in_x = in_x - kernel_x

    # Clamp the input indices
    in_z = tl.where(in_z < 0, 0, in_z)
    in_y = tl.where(in_y < 0, 0, in_y)
    in_x = tl.where(in_x < 0, 0, in_x)

    # Compute the input indices
    in_idx = (in_x * height + in_y) * width + in_z
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * x
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * y
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * z

    # Load input values
    in_val = tl.load(in_ptr + in_idx, mask=in_idx < (batch_size * in_channels * depth * height * width), other=0.0)

    # Compute the output value
    out_val = tl.sum(in_val)

    # Store output value
    out_idx = (out_x * height + out_y) * width + out_z
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * x
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * y
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * z

    tl.store(out_ptr + out_idx, out_val)

# Triton kernel for bias addition
@triton.jit
def bias_add_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width

    # Compute the input and output indices
    in_idx = (x * height + y) * width + z
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * x
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * y
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * z

    in_val = tl.load(in_ptr + in_idx, mask=in_idx < (batch_size * in_channels * depth * height * width), other=0.0)

    # Add bias
    bias_val = tl.load(in_ptr + in_idx, mask=in_idx < (batch_size * in_channels * depth * height * width), other=0.0)

    # Store output value
    out_idx = (x * height + y) * width + z
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * x
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * y
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * z

    tl.store(out_ptr + out_idx, in_val + bias_val)

# Triton kernel for element-wise operations
@triton.jit
def elementwise_ops_kernel(
    in_ptr, out_ptr,
    in_channels, out_channels,
    batch_size, depth, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the 3D index
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x, y, z = offset // (width * height), (offset // width) % height, offset % width

    # Compute the input and output indices
    in_idx = (x * height + y) * width + z
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * x
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * y
    in_idx = in_idx + (batch_size * in_channels * depth * height * width) * z

    in_val = tl.load(in_ptr + in_idx, mask=in_idx < (batch_size * in_channels * depth * height * width), other=0.0)

    # Compute the output value
    out_val = in_val * in_val + in_val

    # Store output value
    out_idx = (x * height + y) * width + z
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * x
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * y
    out_idx = out_idx + (batch_size * out_channels * depth * height * width) * z

    tl.store(out_ptr + out_idx, out_val)

# Load inline CUDA C++ kernel for 3D transposed convolution
conv_transpose_kernel_cuda = """
__global__ void conv_transpose_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int batch_size,
    int depth,
    int height,
    int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;

    int out_z = z + output_padding;
    int out_y = y + output_padding;
    int out_x = x + output_padding;

    int in_z = out_z < 0 ? 0 : out_z;
    int in_y = out_y < 0 ? 0 : out_y;
    int in_x = out_x < 0 ? 0 : out_x;

    int kernel_z = threadIdx.z;
    int kernel_y = threadIdx.y;
    int kernel_x = threadIdx.x;

    in_z -= kernel_z;
    in_y -= kernel_y;
    in_x -= kernel_x;

    in_z = in_z < 0 ? 0 : in_z;
    in_y = in_y < 0 ? 0 : in_y;
    in_x = in_x < 0 ? 0 : in_x;

    int in_idx = (in_x * height + in_y) * width + in_z;
    in_idx += (batch_size * in_channels * depth * height * width) * x;
    in_idx += (batch_size * in_channels * depth * height * width) * y;
    in_idx += (batch_size * in_channels * depth * height * width) * z;

    float in_val = in[in_idx];

    float out_val = in_val;

    int out_idx = (out_x * height + out_y) * width + out_z;
    out_idx += (batch_size * out_channels * depth * height * width) * x;
    out_idx += (batch_size * out_channels * depth * height * width) * y;
    out_idx += (batch_size * out_channels * depth * height * width) * z;

    out[out_idx] = out_val;
}
"""

# Load inline CUDA C++ kernel for bias addition
bias_add_kernel_cuda = """
__global__ void bias_add_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int batch_size,
    int depth,
    int height,
    int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;

    int in_idx = (x * height + y) * width + z;
    in_idx += (batch_size * in_channels * depth * height * width) * x;
    in_idx += (batch_size * in_channels * depth * height * width) * y;
    in_idx += (batch_size * in_channels * depth * height * width) * z;

    float in_val = in[in_idx];

    float bias_val = in_val;

    int out_idx = (x * height + y) * width + z;
    out_idx += (batch_size * out_channels * depth * height * width) * x;
    out_idx += (batch_size * out_channels * depth * height * width) * y;
    out_idx += (batch_size * out_channels * depth * height * width) * z;

    out[out_idx] = in_val + bias_val;
}
"""

# Load inline CUDA C++ kernel for element-wise operations
elementwise_ops_kernel_cuda = """
__global__ void elementwise_ops_kernel(
    const float* in,
    float* out,
    int in_channels,
    int out_channels,
    int batch_size,
    int depth,
    int height,
    int width
) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;
    int z = threadIdx.z + blockIdx.z * blockDim.z;

    int in_idx = (x * height + y) * width + z;
    in_idx += (batch_size * in_channels * depth * height * width) * x;
    in_idx += (batch_size * in_channels * depth * height * width) * y;
    in_idx += (batch_size * in_channels * depth * height * width) * z;

    float in_val = in[in_idx];

    float out_val = in_val * in_val + in_val;

    int out_idx = (x * height + y) * width + z;
    out_idx += (batch_size * out_channels * depth * height * width) * x;
    out_idx += (batch_size * out_channels * depth * height * width) * y;
    out_idx += (batch_size * out_channels * depth * height * width) * z;

    out[out_idx] = out_val;
}
"""

# Load the CUDA kernels
conv_transpose_kernel_cuda = load_inline(
    name="conv_transpose_kernel",
    cpp_sources=[],
    cuda_sources=[conv_transpose_kernel_cuda],
    functions=["conv_transpose_kernel"],
    verbose=False
)

bias_add_kernel_cuda = load_inline(
    name="bias_add_kernel",
    cpp_sources=[],
    cuda_sources=[bias_add_kernel_cuda],
    functions=["bias_add_kernel"],
    verbose=False
)

elementwise_ops_kernel_cuda = load_inline(
    name="elementwise_ops_kernel",
    cpp_sources=[],
    cuda_sources=[elementwise_ops_kernel_cuda],
    functions=["elementwise_ops_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Compute the output shape
        batch_size = x.size(0)
        depth = x.size(2)
        height = x.size(3)
        width = x.size(4)
        out_depth = (depth - 1) * self.stride + self.kernel_size - 2 * self.padding + self.output_padding
        out_height = (height - 1) * self.stride + self.kernel_size - 2 * self.padding + self.output_padding
        out_width = (width - 1) * self.stride + self.kernel_size - 2 * self.padding + self.output_padding

        # Allocate output tensor
        out = torch.empty((batch_size, self.out_channels, out_depth, out_height, out_width), dtype=x.dtype, device=x.device)

        # Launch 3D transposed convolution kernel
        grid = (out_depth, out_height, out_width)
        block = (16, 16, 16)
        conv_transpose_kernel_cuda(
            in=x.contiguous().data_ptr(),
            out=out.data_ptr(),
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            batch_size=batch_size,
            depth=depth,
            height=height,
            width=width,
            grid=grid,
            block=block
        )

        # Launch bias addition kernel
        grid = (out_depth, out_height, out_width)
        block = (16, 16, 16)
        bias_add_kernel_cuda(
            in=out.data_ptr(),
            out=out.data_ptr(),
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            batch_size=batch_size,
            depth=out_depth,
            height=out_height,
            width=out_width,
            grid=grid,
            block=block
        )

        # Launch element-wise operations kernel
        grid = (out_depth, out_height, out_width)
        block = (16, 16, 16)
        elementwise_ops_kernel_cuda(
            in=out.data_ptr(),
            out=out.data_ptr(),
            in_channels=self.out_channels,
            out_channels=self.out_channels,
            batch_size=batch_size,
            depth=out_depth,
            height=out_height,
            width=out_width,
            grid=grid,
            block=block
        )

        return out