import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_depth,
    int kernel_height,
    int kernel_width,
    int stride_depth,
    int stride_height,
    int stride_width,
    int padding_depth,
    int padding_height,
    int padding_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    int n = idx / (out_channels * output_depth * output_height * output_width);
    int remaining = idx % (out_channels * output_depth * output_height * output_width);
    int c = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_depth; ++kd) {
        int d_in_start = d_out * stride_depth - padding_depth + kd;
        if (d_in_start < 0 || d_in_start >= input_depth) continue;

        for (int kh = 0; kh < kernel_height; ++kh) {
            int h_in_start = h_out * stride_height - padding_height + kh;
            if (h_in_start < 0 || h_in_start >= input_height) continue;

            for (int kw = 0; kw < kernel_width; ++kw) {
                int w_in_start = w_out * stride_width - padding_width + kw;
                if (w_in_start < 0 || w_in_start >= input_width) continue;

                int input_idx = n * in_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                d_in_start * input_height * input_width +
                                h_in_start * input_width +
                                w_in_start;

                sum += input[input_idx] * weight[c * kernel_depth * kernel_height * kernel_width + kd * kernel_height * kernel_width + kh * kernel_width + kw];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_depth,
    int stride_height,
    int stride_width,
    int padding_depth,
    int padding_height,
    int padding_width
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int kernel_depth = weight.size(2);
    int kernel_height = weight.size(3);
    int kernel_width = weight.size(4);

    int output_depth = (input_depth - 1) * stride_depth + kernel_depth - 2 * padding_depth;
    int output_height = (input_height - 1) * stride_height + kernel_height - 2 * padding_height;
    int output_width = (input_width - 1) * stride_width + kernel_width - 2 * padding_width;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth,
        input_height,
        input_width,
        kernel_depth,
        kernel_height,
        kernel_width,
        stride_depth,
        stride_height,
        stride_width,
        padding_depth,
        padding_height,
        padding_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_depth, int stride_height, int stride_width, int padding_depth, int padding_height, int padding_width);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.stride[1],
            self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.padding[1],
            self.conv_transpose3d.padding[2]
        )