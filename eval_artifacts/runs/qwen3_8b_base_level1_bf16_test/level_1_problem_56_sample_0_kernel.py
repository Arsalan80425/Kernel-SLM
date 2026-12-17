import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for 2D convolution
@triton.jit
def conv2d_kernel(
    input_ptr, weight_ptr, output_ptr,
    input_channels, output_channels, kernel_h, kernel_w,
    stride_h, stride_w, padding_h, padding_w,
    dilation_h, dilation_w,
    batch_size, height, width,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the output
    pid = tl.program_id(0)
    off_h = pid // (width // BLOCK_SIZE)
    off_w = pid % (width // BLOCK_SIZE)
    h = off_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    w = off_w * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    h = h + padding_h
    w = w + padding_w

    # Load input
    input = tl.load(input_ptr + h * width + w, mask=(h < height + padding_h) & (w < width + padding_w), other=0.0)
    input = input.to(tl.float32)

    # Compute output
    output = tl.zeros((BLOCK_SIZE, output_channels), dtype=tl.float32)
    for k in range(input_channels):
        weight = tl.load(weight_ptr + k * output_channels * kernel_h * kernel_w, mask=(h < kernel_h) & (w < kernel_w), other=0.0)
        output += tl.dot(input, weight)
    output = output.to(tl.bfloat16)

    # Store output
    tl.store(output_ptr + h * width + w, output)

def conv2d_launcher(
    input, weight, output,
    input_channels, output_channels, kernel_h, kernel_w,
    stride_h, stride_w, padding_h, padding_w,
    dilation_h, dilation_w,
    batch_size, height, width
):
    grid = (width // 128) * (height // 128)
    conv2d_kernel[grid, 128](input, weight, output, input_channels, output_channels, kernel_h, kernel_w,
                              stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w,
                              batch_size, height, width)

# Custom CUDA C++ kernel for 2D convolution
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void conv2d_kernel(
    const half* input, const half* weight, half* output,
    int input_channels, int output_channels, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int batch_size, int height, int width
) {
    int pid = threadIdx.x + blockIdx.x * blockDim.x;
    int off_h = pid / (width / 128);
    int off_w = pid % (width / 128);
    int h = off_h * 128 + threadIdx.y;
    int w = off_w * 128 + threadIdx.z;

    h += padding_h;
    w += padding_w;

    float4 input_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 4; ++i) {
        int input_h = h + i * dilation_h;
        int input_w = w + i * dilation_w;
        if (input_h < height + padding_h && input_w < width + padding_w) {
            input_val.x += __half2float(input[input_h * width + input_w]);
            input_val.y += __half2float(input[input_h * width + input_w + 1]);
            input_val.z += __half2float(input[input_h * width + input_w + 2]);
            input_val.w += __half2float(input[input_h * width + input_w + 3]);
        }
    }

    float4 output_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < input_channels; ++k) {
        for (int o = 0; o < output_channels; ++o) {
            float4 weight_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = 0; i < 4; ++i) {
                int weight_h = i * dilation_h;
                int weight_w = i * dilation_w;
                if (weight_h < kernel_h && weight_w < kernel_w) {
                    int weight_idx = k * output_channels * kernel_h * kernel_w + o * kernel_h * kernel_w + weight_h * kernel_w + weight_w;
                    weight_val.x += __half2float(weight[weight_idx]);
                    weight_val.y += __half2float(weight[weight_idx + 1]);
                    weight_val.z += __half2float(weight[weight_idx + 2]);
                    weight_val.w += __half2float(weight[weight_idx + 3]);
                }
            }
            output_val.x += input_val.x * weight_val.x + input_val.y * weight_val.y + input_val.z * weight_val.z + input_val.w * weight_val.w;
            output_val.y += input_val.x * weight_val.x + input_val.y * weight_val.y + input_val.z * weight_val.z + input_val.w * weight_val.w;
            output_val.z += input_val.x * weight_val.x + input_val.y * weight_val.y + input_val.z * weight_val.z + input_val.w * weight_val.w;
            output_val.w += input_val.x * weight_val.x + input_val.y * weight_val.y + input_val.z * weight_val.z + input_val.w * weight_val.w;
        }
    }

    output_val.x = __float2half(output_val.x);
    output_val.y = __float2half(output_val.y);
    output_val.z = __float2half(output_val.z);
    output_val.w = __float2half(output_val.w);

    int output_idx = (h - padding_h) * width + (w - padding_w);
    output[output_idx] = output_val.x;
    output[output_idx + 1] = output_val.y;
    output[output_idx + 2] = output_val.z;
    output[output_idx + 3] = output_val.w;
}

__global__ void conv2d_launcher(
    const half* input, const half* weight, half* output,
    int input_channels, int output_channels, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int batch_size, int height, int width
) {
    int grid_size = (width / 128) * (height / 128);
    int block_size = 128;
    int threads_per_block = 128;
    int blocks_per_grid = grid_size;
    conv2d_kernel<<<blocks_per_grid, threads_per_block>>>(input, weight, output, input_channels, output_channels, kernel_h, kernel_w,
                                                          stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w,
                                                          batch_size, height, width);
}
"""

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

        # Register custom CUDA kernel
        self.conv2d_kernel = load_inline(
            name="conv2d_kernel",
            cpp_sources=cpp_sources,
            cuda_sources="",
            functions=["conv2d_launcher"],
            verbose=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        batch_size, in_channels, height, width = x.shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation

        # Compute output dimensions
        out_height = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
        out_width = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1

        # Initialize output
        output = torch.empty((batch_size, self.out_channels, out_height, out_width), dtype=torch.bfloat16, device=x.device)

        # Launch kernel
        self.conv2d_kernel.conv2d_launcher(
            x.data_ptr(),  # input
            torch.empty((self.in_channels, self.out_channels, kernel_h, kernel_w), dtype=torch.bfloat16, device=x.device).data_ptr(),  # weight
            output.data_ptr(),  # output
            self.in_channels, self.out_channels, kernel_h, kernel_w,
            stride_h, stride_w, padding_h, padding_w,
            dilation_h, dilation_w,
            batch_size, height, width
        )

        return output