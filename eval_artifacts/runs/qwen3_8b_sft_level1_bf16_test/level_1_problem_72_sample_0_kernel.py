import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output->numel();
    if (idx >= total_elements) return;

    // Calculate output indices
    int output_idx = idx;
    int out_depth = output_depth;
    int out_height = output_height;
    int out_width = output_width;

    // Calculate input indices
    int input_depth = (out_depth - output_padding_depth) * stride_depth - 2 * padding_depth;
    int input_height = (out_height - output_padding_height) * stride_height - 2 * padding_height;
    int input_width = (out_width - output_padding_width) * stride_width - 2 * padding_width;

    // Calculate channel indices
    int input_channel = (idx / out_channels) % in_channels;
    int input_group = (idx / out_channels) / in_channels;

    // Apply kernel and sum
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_depth; ++kd) {
        int id = input_depth + kd;
        if (id < 0 || id >= input_depth) continue;
        for (int kh = 0; kh < kernel_height; ++kh) {
            int ih = input_height + kh;
            if (ih < 0 || ih >= input_height) continue;
            for (int kw = 0; kw < kernel_width; ++kw) {
                int iw = input_width + kw;
                if (iw < 0 || iw >= input_width) continue;
                int input_idx = input_group * in_channels + input_channel + kd * in_channels * kernel_height * kernel_width + kh * in_channels * kernel_width + kw;
                sum += input[input_idx];
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int groups
) {
    int kernel_depth = kernel_size[0], kernel_height = kernel_size[1], kernel_width = kernel_size[2];
    int stride_depth = stride[0], stride_height = stride[1], stride_width = stride[2];
    int padding_depth = padding[0], padding_height = padding[1], padding_width = padding[2];
    int output_padding_depth = output_padding[0], output_padding_height = output_padding[1], output_padding_width = output_padding[2];

    auto output = torch::empty_like(input, options().dtype(torch::kFloat32));
    int num_output_elements = output.numel();

    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        output_padding_depth, output_padding_height, output_padding_width,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int in_channels, int out_channels, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding, int groups);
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
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.in_channels,
            self.conv_transpose3d.out_channels,
            self.conv_transpose3d.kernel_size,
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.output_padding,
            self.conv_transpose3d.groups
        )