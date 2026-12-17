import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for min operation with a constant
@triton.jit
def min_with_constant_kernel(x, out, constant, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements
    x_block = tl.load(x + block_start + mask, mask)
    out_block = tl.where(x_block < constant, x_block, constant)
    tl.store(out + block_start, out_block, mask)

# Triton kernel for bias addition
@triton.jit
def add_bias_kernel(x, bias, out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements
    x_block = tl.load(x + block_start + mask, mask)
    bias_block = tl.load(bias + block_start + mask, mask)
    out_block = x_block + bias_block
    tl.store(out + block_start, out_block, mask)

# Triton kernel for scaling
@triton.jit
def scale_kernel(x, out, scaling_factor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_end = block_start + BLOCK_SIZE
    mask = tl.arange(0, BLOCK_SIZE) < n_elements
    x_block = tl.load(x + block_start + mask, mask)
    out_block = x_block * scaling_factor
    tl.store(out + block_start, out_block, mask)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.constant_value = constant_value
        self.bias_shape = bias_shape
        self.scaling_factor = scaling_factor

        # Custom CUDA C++ kernel for convolution
        cpp_sources = """
        #include <cuda_runtime.h>
        #include <cuda_profiler_api.h>
        #include <cmath>

        extern "C" __global__ void conv2d_kernel(
            const float* input,
            const float* weight,
            float* output,
            int batch_size,
            int in_channels,
            int out_channels,
            int kernel_size,
            int height,
            int width,
            int out_height,
            int out_width
        ) {
            int idx = threadIdx.x + blockIdx.x * blockDim.x;
            int batch = idx / (out_height * out_width * out_channels);
            int channel = (idx / (out_height * out_width)) % out_channels;
            int out_h = (idx / out_width) % out_height;
            int out_w = idx % out_width;

            float val = 0.0f;
            for (int b = 0; b < in_channels; ++b) {
                for (int kh = 0; kh < kernel_size; ++kh) {
                    for (int kw = 0; kw < kernel_size; ++kw) {
                        int in_h = out_h + kh;
                        int in_w = out_w + kw;
                        if (in_h >= 0 && in_h < height && in_w >= 0 && in_w < width) {
                            int in_idx = batch * in_channels * height * width + b * height * width + in_h * width + in_w;
                            int weight_idx = b * out_channels * kernel_size * kernel_size + channel * kernel_size * kernel_size + kh * kernel_size + kw;
                            val += input[in_idx] * weight[weight_idx];
                        }
                    }
                }
            }
            output[idx] = val;
        }
        """

        self.conv_kernel = load_inline(
            name="conv2d_kernel",
            cpp_sources=cpp_sources,
            functions=["conv2d_kernel"],
            verbose=False
        )

        # Initialize bias
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Get input dimensions
        batch_size, in_channels, height, width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        out_height = height - kernel_size + 1
        out_width = width - kernel_size + 1

        # Allocate output for convolution
        output = torch.empty(batch_size * out_channels * out_height * out_width, dtype=x.dtype, device=x.device)

        # Launch convolution kernel
        grid_size = (batch_size * out_channels * out_height * out_width + 255) // 256
        self.conv_kernel(
            input=x,
            weight=self.weight,
            output=output,
            batch_size=batch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            height=height,
            width=width,
            out_height=out_height,
            out_width=out_width,
            grid=(grid_size, 1, 1),
            block=(256, 1, 1)
        )

        # Cast to float32 for min operation
        output = output.to(torch.float32)

        # Apply min with constant
        output = output.to(x.dtype)
        output = output.contiguous()
        n_elements = output.numel()
        min_output = torch.empty(n_elements, dtype=x.dtype, device=x.device)
        min_with_constant_kernel[(n_elements + 255) // 256, (256,)](
            x=output,
            out=min_output,
            constant=self.constant_value,
            n_elements=n_elements
        )

        # Add bias
        bias = self.bias.expand_as(min_output)
        add_bias_kernel[(n_elements + 255) // 256, (256,)](
            x=min_output,
            bias=bias,
            out=output,
            n_elements=n_elements
        )

        # Scale
        scale_kernel[(n_elements + 255) // 256, (256,)](
            x=output,
            out=output,
            scaling_factor=self.scaling_factor,
            n_elements=n_elements
        )

        return output.view(batch_size, out_channels, out_height, out_width)