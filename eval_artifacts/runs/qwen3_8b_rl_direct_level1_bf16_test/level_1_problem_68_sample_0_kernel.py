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
    if (idx >= batch_size * out_channels * output_depth * output_width * output_height) {
        return;
    }

    int b = idx / (out_channels * output_depth * output_width * output_height);
    int remaining = idx % (out_channels * output_depth * output_width * output_height);
    int c = remaining / (output_depth * output_width * output_height);
    remaining %= (output_depth * output_width * output_height);
    int d_out = remaining / (output_width * output_height);
    remaining %= (output_width * output_height);
    int w_out = remaining / output_height;
    int h_out = remaining % output_height;

    int input_d_start = d_out * stride_depth - padding_depth;
    int input_w_start = w_out * stride_width - padding_width;
    int input_h_start = h_out * stride_height - padding_height;

    float sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int input_c = c * groups + g;
        int output_c = c * groups + g;

        for (int kd = 0; kd < kernel_depth; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= input_depth) continue;

            for (int kw = 0; kw < kernel_width; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;

                for (int kh = 0; kh < kernel_height; ++kh) {
                    int input_h = input_h_start + kh;
                    if (input_h < 0 || input_h >= input_height) continue;

                    int input_idx = b * in_channels * input_depth * input_width * input_height +
                                    input_c * input_depth * input_width * input_height +
                                    input_d * input_width * input_height +
                                    input_w * input_height +
                                    input_h;

                    int weight_idx = g * in_channels * out_channels * kernel_depth * kernel_width * kernel_height +
                                     output_c * kernel_depth * kernel_width * kernel_height +
                                     kd * kernel_width * kernel_height +
                                     kw * kernel_height +
                                     kh;

                    float val = input[input_idx] * weight[weight_idx];
                    sum += val;
                }
            }
        }
    }

    if (bias) {
        sum += bias[c];
    }

    int output_idx = b * out_channels * output_depth * output_width * output_height +
                     c * output_depth * output_width * output_height +
                     d_out * output_width * output_height +
                     w_out * output_height +
                     h_out;

    output[output_idx] = sum;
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
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);

    int out_channels = weight.size(0);
    int output_depth = (input_depth - 1) * stride_depth + kernel_depth - 2 * padding_depth + output_padding_depth;
    int output_width = (input_width - 1) * stride_width + kernel_width - 2 * padding_width + output_padding_width;
    int output_height = (input_height - 1) * stride_height + kernel_height - 2 * padding_height + output_padding_height;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_width, output_height}, input.options());

    int total_elements = batch_size * out_channels * output_depth * output_width * output_height;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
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
);
"""

# Load the CUDA extension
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
        kernel_depth, kernel_width, kernel_height = self.conv_transpose3d.kernel_size
        stride_depth, stride_width, stride_height = self.conv_transpose3d.stride
        padding_depth, padding_width, padding_height = self.conv_transpose3d.padding
        output_padding_depth, output_padding_width, output_padding_height = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups

        return conv_transpose3d.conv_transpose3d_cuda(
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