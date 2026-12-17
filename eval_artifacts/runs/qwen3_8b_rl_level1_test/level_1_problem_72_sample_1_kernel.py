import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_depth,
    int kernel_height,
    int kernel_width,
    int stride_depth,
    int stride_height,
    int stride_width,
    int padding_depth,
    int padding_height,
    int padding_width,
    int output_padding_depth,
    int output_padding_height,
    int output_padding_width,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_output_elements) return;

    // Calculate output indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input indices
    int input_d_start = (d - padding_depth) * stride_depth;
    int input_h_start = (h - padding_height) * stride_height;
    int input_w_start = (w - padding_width) * stride_width;

    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int input_c = c * groups + g;
        if (input_c >= input_channels) break;

        for (int kd = 0; kd < kernel_depth; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= input_depth) continue;

            for (int kh = 0; kh < kernel_height; ++kh) {
                int input_h = input_h_start + kh;
                if (input_h < 0 || input_h >= input_height) continue;

                for (int kw = 0; kw < kernel_width; ++kw) {
                    int input_w = input_w_start + kw;
                    if (input_w < 0 || input_w >= input_width) continue;

                    int input_idx = n * input_channels * input_depth * input_height * input_width +
                                    input_c * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;
                    sum += input[input_idx];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int output_channels,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int groups
) {
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - 1) * stride[0] + kernel_size[0] - 2 * padding[0] + output_padding[0];
    int output_height = (input_height - 1) * stride[1] + kernel_size[1] - 2 * padding[1] + output_padding[1];
    int output_width = (input_width - 1) * stride[2] + kernel_size[2] - 2 * padding[2] + output_padding[2];

    auto output = torch::empty({input.size(0), output_channels, output_depth, output_height, output_width}, input.options());

    int total_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_output_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size[0],
        kernel_size[1],
        kernel_size[2],
        stride[0],
        stride[1],
        stride[2],
        padding[0],
        padding[1],
        padding[2],
        output_padding[0],
        output_padding[1],
        output_padding[2],
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int output_channels,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int groups
);
"""

# Compile and load CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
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
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.out_channels,
            self.conv_transpose3d.kernel_size,
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.output_padding,
            self.conv_transpose3d.groups
        )