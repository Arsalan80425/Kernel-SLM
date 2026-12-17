import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for transposed convolution
@triton.jit
def conv_transpose_kernel(
    input_ptr, output_ptr, weight_ptr, bias_ptr,
    in_channels, out_channels, kernel_size,
    stride, padding, dilation,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_h = offset // (width * out_channels)
    o_w = (offset // out_channels) % width
    o_c = offset % out_channels

    # Compute input indices
    i_h = (o_h * stride) - padding
    i_w = (o_w * stride) - padding
    i_c = o_c

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        # Load input
        i_idx = (i_c * height * width) + (i_h * width) + i_w
        input_val = tl.load(input_ptr + i_idx, mask=offset < batch_size * in_channels * height * width, other=0.0)

        # Load weight
        w_idx = (i_c * out_channels) + o_c
        weight_val = tl.load(weight_ptr + w_idx, other=0.0)

        # Multiply and accumulate
        output += input_val * weight_val

    # Add bias
    bias_val = tl.load(bias_ptr + o_c, other=0.0)
    output += bias_val

    # Store output
    tl.store(output_ptr + offset, output)

# Triton kernel for global average pooling
@triton.jit
def avg_pool_kernel(
    input_ptr, output_ptr,
    in_channels, out_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % out_channels
    o_h = (offset // out_channels) % height
    o_w = offset // (out_channels * height)

    # Compute input indices
    i_c = o_c
    i_h = o_h
    i_w = o_w

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        i_idx = (i_c * height * width) + (i_h * width) + i_w
        input_val = tl.load(input_ptr + i_idx, mask=offset < batch_size * in_channels * height * width, other=0.0)
        output += input_val

    # Average
    output /= in_channels

    # Store output
    tl.store(output_ptr + offset, output)

# Triton kernel for log-sum-exp
@triton.jit
def logsumexp_kernel(
    input_ptr, output_ptr,
    in_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % in_channels
    o_h = (offset // in_channels) % height
    o_w = offset // (in_channels * height)

    # Compute input indices
    i_c = o_c
    i_h = o_h
    i_w = o_w

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        i_idx = (i_c * height * width) + (i_h * width) + i_w
        input_val = tl.load(input_ptr + i_idx, mask=offset < batch_size * in_channels * height * width, other=0.0)
        output += input_val

    # Log-sum-exp
    max_val = tl.max(output)
    output -= max_val
    output = tl.exp(output)
    output = tl.log(tl.sum(output))
    output += max_val

    # Store output
    tl.store(output_ptr + offset, output)

# Triton kernel for sum
@triton.jit
def sum_kernel(
    input_ptr, output_ptr,
    in_channels, height, width,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    o_c = offset % in_channels
    o_h = (offset // in_channels) % height
    o_w = offset // (in_channels * height)

    # Compute input indices
    i_c = o_c
    i_h = o_h
    i_w = o_w

    # Initialize output
    output = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    # Iterate over input channels
    for i_c in range(in_channels):
        i_idx = (i_c * height * width) + (i_h * width) + i_w
        input_val = tl.load(input_ptr + i_idx, mask=offset < batch_size * in_channels * height * width, other=0.0)
        output += input_val

    # Store output
    tl.store(output_ptr + offset, output)

# Custom CUDA C++ kernel for transposed convolution
cpp_sources = """
#include <cuda_runtime.h>
#include <math_constants.h>

__global__ void conv_transpose_kernel(
    const float* input, float* output, const float* weight, const float* bias,
    int in_channels, int out_channels, int kernel_size,
    int stride, int padding, int dilation,
    int batch_size, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid;
    int o_h = offset / (width * out_channels);
    int o_w = (offset / out_channels) % width;
    int o_c = offset % out_channels;

    int i_h = (o_h * stride) - padding;
    int i_w = (o_w * stride) - padding;
    int i_c = o_c;

    float val = 0.0f;
    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_idx = (i_c * height * width) + (i_h * width) + i_w;
        val += input[i_idx] * weight[(i_c * out_channels) + o_c];
    }
    val += bias[o_c];
    output[offset] = val;
}
"""

# Custom CUDA C++ kernel for global average pooling
cpp_sources += """
__global__ void avg_pool_kernel(
    const float* input, float* output,
    int in_channels, int out_channels, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid;
    int o_c = offset % out_channels;
    int o_h = (offset / out_channels) % height;
    int o_w = offset / (out_channels * height);

    float val = 0.0f;
    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_idx = (i_c * height * width) + (o_h * width) + o_w;
        val += input[i_idx];
    }
    val /= in_channels;
    output[offset] = val;
}
"""

# Custom CUDA C++ kernel for log-sum-exp
cpp_sources += """
__global__ void logsumexp_kernel(
    const float* input, float* output,
    int in_channels, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid;
    int o_c = offset % in_channels;
    int o_h = (offset / in_channels) % height;
    int o_w = offset / (in_channels * height);

    float val = 0.0f;
    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_idx = (i_c * height * width) + (o_h * width) + o_w;
        val += input[i_idx];
    }
    float max_val = __nvvm_fmaxf(val, 0.0f);
    val -= max_val;
    val = __nvvm_expf(val);
    val = __nvvm_logf(__nvvm_fsumf(val));
    val += max_val;
    output[offset] = val;
}
"""

# Custom CUDA C++ kernel for sum
cpp_sources += """
__global__ void sum_kernel(
    const float* input, float* output,
    int in_channels, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int offset = pid;
    int o_c = offset % in_channels;
    int o_h = (offset / in_channels) % height;
    int o_w = offset / (in_channels * height);

    float val = 0.0f;
    for (int i_c = 0; i_c < in_channels; ++i_c) {
        int i_idx = (i_c * height * width) + (o_h * width) + o_w;
        val += input[i_idx];
    }
    output[offset] = val;
}
"""

# Load the CUDA C++ kernels
custom_ops = load_inline(
    name="custom_ops",
    cpp_sources=cpp_sources,
    functions=[
        "conv_transpose_kernel",
        "avg_pool_kernel",
        "logsumexp_kernel",
        "sum_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape, dtype=torch.bfloat16))

    def forward(self, x):
        # Transposed convolution
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = 2
        padding = 1
        dilation = 1

        # Allocate output
        output_shape = (batch_size, out_channels, height * stride, width * stride)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch transposed convolution kernel
        grid = (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] + 255) // 256
        custom_ops.conv_transpose_kernel[grid, 256](
            x.data_ptr(), output.data_ptr(), None, self.bias.data_ptr(),
            in_channels, out_channels, kernel_size,
            stride, padding, dilation,
            batch_size, height, width
        )

        # Global average pooling
        output_shape = (batch_size, out_channels, 1, 1)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch global average pooling kernel
        grid = (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] + 255) // 256
        custom_ops.avg_pool_kernel[grid, 256](
            output.data_ptr(), output.data_ptr(),
            in_channels, out_channels, height, width
        )

        # Add bias
        output += self.bias

        # Log-sum-exp
        output_shape = (batch_size, out_channels, 1, 1)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch log-sum-exp kernel
        grid = (output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] + 255) // 256
        custom_ops.logsumexp_kernel[grid, 256](
            output.data_ptr(), output.data_ptr(),
            in_channels, height, width
        )

        # Sum
        output_shape = (batch_size, out_channels)
        output = torch.empty(output_shape, dtype=x.dtype, device=x.device)

        # Launch sum kernel
        grid = (output_shape[0] * output_shape[1] + 255) // 256
        custom_ops.sum_kernel[grid, 256](
            output.data_ptr(), output.data_ptr(),
            in_channels, height, width
        )

        # Multiplication
        output *= 10.0

        return output