import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_width,
    int input_height,
    int kernel_width,
    int kernel_height,
    int stride,
    int padding,
    int dilation,
    int output_width,
    int output_height
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * output_height * output_width) {
        return;
    }

    int b = index / (out_channels * output_height * output_width);
    int remainder = index % (out_channels * output_height * output_width);
    int c_out = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int input_offset = b * in_channels * input_height * input_width + c_in * input_height * input_width;
        int weight_offset = c_in * out_channels * kernel_height * kernel_width + c_out * kernel_height * kernel_width;

        for (int i = h_out * stride - padding; i <= h_out * stride + kernel_height * dilation - padding; i += dilation) {
            for (int j = w_out * stride - padding; j <= w_out * stride + kernel_width * dilation - padding; j += dilation) {
                int input_h = i + kernel_height * dilation / 2;
                int input_w = j + kernel_width * dilation / 2;

                if (input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                    float val = input[input_offset + input_h * input_width + input_w];
                    float w_val = weight[weight_offset + (i + padding) * kernel_width + (j + padding)];
                    sum += val * w_val;
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    output[index] = sum;
}

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_width = input.size(3);
    int input_height = input.size(2);
    int kernel_width = weight.size(3);
    int kernel_height = weight.size(2);
    int out_channels = weight.size(0);
    int output_width = (input_width + 2 * padding - dilation * (kernel_width - 1) - 1) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation * (kernel_height - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_height, output_width}, input.options());

    int num_elements = batch_size * out_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_width,
        input_height,
        kernel_width,
        kernel_height,
        stride,
        padding,
        dilation,
        output_width,
        output_height
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int dilation);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )