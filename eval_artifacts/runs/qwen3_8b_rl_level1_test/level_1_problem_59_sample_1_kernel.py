import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused 3D convolution CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int input_channels,
    int input_height,
    int input_width,
    int input_depth,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output = batch_size * output_channels * input_depth * input_width * input_height;
    if (output_index >= total_output) return;

    // Decompose output index into 5D indices
    int n = output_index / (output_channels * input_depth * input_width * input_height);
    output_index %= (output_channels * input_depth * input_width * input_height);
    int d_out = output_index / (output_channels * input_width * input_height);
    output_index %= (output_channels * input_width * input_height);
    int h_out = output_index / (output_channels * input_width);
    output_index %= (output_channels * input_width);
    int w_out = output_index / output_channels;
    int c_out = output_index % output_channels;

    // Calculate input window start positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;
    int d_start = d_out * stride - padding;

    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int c_in = c_out * groups + g;
        int w_offset = g * input_channels / groups;
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int h_in = h_start + i * dilation;
                int w_in = w_start + j * dilation;
                if (h_in < 0 || h_in >= input_height || w_in < 0 || w_in >= input_width || d_start < 0 || d_start >= input_depth) {
                    continue;
                }
                int input_idx = n * input_channels * input_height * input_width * input_depth +
                               (c_in + w_offset) * input_height * input_width * input_depth +
                               h_in * input_width * input_depth +
                               w_in * input_depth +
                               d_start;
                int weight_idx = g * input_channels / groups * output_channels + (c_in + w_offset) * output_channels + c_out;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[output_index] = sum;
}

torch::Tensor fused_conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int input_depth = input.size(4);
    int output_channels = weight.size(0);
    int kernel_size = weight.size(1);
    int groups = input_channels / output_channels;

    int D_out = (input_depth - kernel_size) / stride + 1;
    int H_out = (input_height - kernel_size) / stride + 1;
    int W_out = (input_width - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, D_out, H_out, W_out}, input.options());

    int total_output = output.numel();
    int block_size = 256;
    int grid_size = (total_output + block_size - 1) / block_size;

    fused_conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        input_channels,
        input_height,
        input_width,
        input_depth,
        output_channels,
        kernel_size,
        stride,
        padding,
        1,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Load the CUDA extension
fused_conv3d = load_inline(
    name='fused_conv3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv3d.fused_conv3d_cuda(x, self.conv3d.weight, self.conv3d.stride[1], self.conv3d.padding[1])