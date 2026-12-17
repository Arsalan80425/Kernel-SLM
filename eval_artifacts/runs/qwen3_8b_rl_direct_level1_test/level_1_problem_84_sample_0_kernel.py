import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int batch_size,
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_h * output_w) return;

    int b = idx / (output_h * output_w);
    int remaining = idx % (output_h * output_w);
    int h = remaining / output_w;
    int w = remaining % output_w;

    int input_start_h = h * stride - padding;
    int input_start_w = w * stride - padding;

    float sum = 0.0f;

    for (int c = 0; c < in_channels; ++c) {
        int input_offset = b * in_channels * input_h * input_w + c * input_h * input_w;
        int weight_offset = c * kernel_size * kernel_size;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int input_h_start = input_start_h + kh;
            if (input_h_start < 0 || input_h_start >= input_h) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_w_start = input_start_w + kw;
                if (input_w_start < 0 || input_w_start >= input_w) continue;

                int input_idx = input_offset + input_h_start * input_w + input_w_start;
                int weight_idx = weight_offset + kh * kernel_size + kw;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    if (bias) {
        sum += bias[0];
    }

    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(1);
    int batch_size = input.size(0);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        batch_size,
        input_h,
        input_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Load the CUDA extension
depthwise_conv2d = load_inline(
    name='depthwise_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv2d.depthwise_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )