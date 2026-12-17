import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_depth,
    int kernel_width,
    int kernel_height,
    int stride_depth,
    int stride_width,
    int stride_height,
    int padding_depth,
    int padding_width,
    int padding_height,
    int output_padding_depth,
    int output_padding_width,
    int output_padding_height,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;

    int c_in = c_out * in_channels / out_channels;
    int g = c_out / (in_channels / groups);
    int c_in_g = c_in % (in_channels / groups);

    int input_d_start = b * in_channels * depth * width * height + g * in_channels / groups * depth * width * height + c_in_g * depth * width * height;
    int output_d_start = b * out_channels * (depth + 2 * padding_depth + output_padding_depth) * (width + 2 * padding_width + output_padding_width) * (height + 2 * padding_height + output_padding_height) + g * out_channels * (depth + 2 * padding_depth + output_padding_depth) * (width + 2 * padding_width + output_padding_width) * (height + 2 * padding_height + output_padding_height) + c_out * (depth + 2 * padding_depth + output_padding_depth) * (width + 2 * padding_width + output_padding_width) * (height + 2 * padding_height + output_padding_height);

    for (int d = 0; d < depth + 2 * padding_depth + output_padding_depth; d++) {
        for (int w = 0; w < width + 2 * padding_width + output_padding_width; w++) {
            for (int h = 0; h < height + 2 * padding_height + output_padding_height; h++) {
                int input_d = d - padding_depth;
                int input_w = w - padding_width;
                int input_h = h - padding_height;

                if (input_d >= 0 && input_d < depth && input_w >= 0 && input_w < width && input_h >= 0 && input_h < height) {
                    int input_idx = input_d_start + input_d * width * height + input_w * height + input_h;
                    float val = input[input_idx];

                    if (val != 0.0f) {
                        int output_idx = output_d_start + d * (width + 2 * padding_width + output_padding_width) * (height + 2 * padding_height + output_padding_height) + w * (height + 2 * padding_height + output_padding_height) + h;
                        output[output_idx] += val * weight[c_in_g * kernel_depth * kernel_width * kernel_height + input_d * kernel_width * kernel_height + input_w * kernel_height + input_h];
                    }
                }
            }
        }
    }
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_depth,
    int kernel_width,
    int kernel_height,
    int stride_depth,
    int stride_width,
    int stride_height,
    int padding_depth,
    int padding_width,
    int padding_height,
    int output_padding_depth,
    int output_padding_width,
    int output_padding_height,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int depth = input.size(2);
    int width = input.size(3);
    int height = input.size(4);

    int output_depth = depth + 2 * padding_depth + output_padding_depth;
    int output_width = width + 2 * padding_width + output_padding_width;
    int output_height = height + 2 * padding_height + output_padding_height;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_width, output_height}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_depth,
        kernel_width,
        kernel_height,
        stride_depth,
        stride_width,
        stride_height,
        padding_depth,
        padding_width,
        padding_height,
        output_padding_depth,
        output_padding_width,
        output_padding_height,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_depth, int kernel_width, int kernel_height, int stride_depth, int stride_width, int stride_height, int padding_depth, int padding_width, int padding_height, int output_padding_depth, int output_padding_width, int output_padding_height, int groups);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_depth, kernel_width, kernel_height = self.conv_transpose3d.kernel_size
        stride_depth, stride_width, stride_height = self.conv_transpose3d.stride
        padding_depth, padding_width, padding_height = self.conv_transpose3d.padding
        output_padding_depth, output_padding_width, output_padding_height = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups

        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            kernel_depth,
            kernel_width,
            kernel_height,
            stride_depth,
            stride_width,
            stride_height,
            padding_depth,
            padding_width,
            padding_height,
            output_padding_depth,
            output_padding_width,
            output_padding_height,
            groups
        )