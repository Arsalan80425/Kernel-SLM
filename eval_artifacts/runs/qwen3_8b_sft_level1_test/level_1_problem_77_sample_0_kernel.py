import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D transposed convolution
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int dilation_depth, int dilation_height, int dilation_width,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_depth * output_height * output_width) return;

    int b = index / (out_channels * output_depth * output_height);
    int remainder = index % (out_channels * output_depth * output_height);
    int c_out = remainder / (output_depth * output_height);
    remainder %= (output_depth * output_height);
    int d_out = remainder / output_height;
    int h_out = remainder % output_height;

    int c_in = c_out;  // Assuming input channels match output channels for simplicity

    int start_d = d_out * stride_depth - padding_depth;
    int start_h = h_out * stride_height - padding_height;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_depth; ++kd) {
        int d_in = start_d + kd * dilation_depth;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kh = 0; kh < kernel_height; ++kh) {
            int h_in = start_h + kh * dilation_height;
            if (h_in < 0 || h_in >= input_height) continue;

            for (int kw = 0; kw < kernel_width; ++kw) {
                int w_in = kw * dilation_width + start_w;
                if (w_in < 0 || w_in >= input_width) continue;

                int input_idx = (b * in_channels * input_depth * input_height * input_width) +
                                (c_in * input_depth * input_height * input_width) +
                                (d_in * input_height * input_width) +
                                (h_in * input_width) +
                                w_in;
                sum += input[input_idx] * weight[kd * kernel_height * kernel_width + kh * kernel_width + kw];
            }
        }
    }

    sum += bias[c_out];
    output[index] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_depth,
    int stride_height,
    int stride_width,
    int padding_depth,
    int padding_height,
    int padding_width,
    int dilation_depth,
    int dilation_height,
    int dilation_width
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int kernel_depth = weight.size(2);
    int kernel_height = weight.size(3);
    int kernel_width = weight.size(4);

    int output_depth = (input_depth + 2 * padding_depth - dilation_depth * (kernel_depth - 1) - 1) / stride_depth + 1;
    int output_height = (input_height + 2 * padding_height - dilation_height * (kernel_height - 1) - 1) / stride_height + 1;
    int output_width = (input_width + 2 * padding_width - dilation_width * (kernel_width - 1) - 1) / stride_width + 1;

    auto output = torch::empty({batch_size, in_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        output.size(1),
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        dilation_depth, dilation_height, dilation_width,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_depth,
    int stride_height,
    int stride_width,
    int padding_depth,
    int padding_height,
    int padding_width,
    int dilation_depth,
    int dilation_height,
    int dilation_width
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.stride[1],
            self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.padding[1],
            self.conv_transpose3d.padding[2],
            self.conv_transpose3d.dilation[0],
            self.conv_transpose3d.dilation[1],
            self.conv_transpose3d.dilation[2]
        )