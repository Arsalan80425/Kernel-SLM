import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D transpose convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int input_channels,
    int output_channels,
    int input_depth,
    int input_width,
    int input_height,
    int output_depth,
    int output_width,
    int output_height,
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
    if (idx >= batch_size * output_channels * output_depth * output_width * output_height) return;

    // Calculate output indices
    int n = idx / (output_channels * output_depth * output_width * output_height);
    int c_out = (idx / (output_depth * output_width * output_height)) % output_channels;
    int d_out = (idx / (output_width * output_height)) % output_depth;
    int w_out = (idx / output_height) % output_width;
    int h_out = idx % output_height;

    // Calculate input indices
    int d_in_start = d_out * stride_depth - padding_depth;
    int w_in_start = w_out * stride_width - padding_width;
    int h_in_start = h_out * stride_height - padding_height;

    int c_in = c_out * input_channels / output_channels;
    int c_out_in_group = c_out % (input_channels / groups);

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_depth; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= input_depth) continue;

        for (int kw = 0; kw < kernel_width; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= input_width) continue;

            for (int kh = 0; kh < kernel_height; ++kh) {
                int h_in = h_in_start + kh;
                if (h_in < 0 || h_in >= input_height) continue;

                int input_idx = n * input_channels * input_depth * input_width * input_height +
                                c_in * input_depth * input_width * input_height +
                                d_in * input_width * input_height +
                                w_in * input_height +
                                h_in;

                int weight_idx = c_out_in_group * (input_channels / groups) * kernel_depth * kernel_width * kernel_height +
                                 kd * kernel_width * kernel_height +
                                 kw * kernel_height +
                                 kh;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    if (bias) {
        sum += bias[c_out_in_group];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_depth,
    int64_t stride_width,
    int64_t stride_height,
    int64_t padding_depth,
    int64_t padding_width,
    int64_t padding_height,
    int64_t output_padding_depth,
    int64_t output_padding_width,
    int64_t output_padding_height,
    int64_t groups
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_width = input.size(3);
    int input_height = input.size(4);

    int output_channels = weight.size(0);
    int kernel_depth = weight.size(2);
    int kernel_width = weight.size(3);
    int kernel_height = weight.size(4);

    int output_depth = (input_depth + 2 * padding_depth - kernel_depth + output_padding_depth) / stride_depth + 1;
    int output_width = (input_width + 2 * padding_width - kernel_width + output_padding_width) / stride_width + 1;
    int output_height = (input_height + 2 * padding_height - kernel_height + output_padding_height) / stride_height + 1;

    auto output = torch::empty({batch_size, output_channels, output_depth, output_width, output_height}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_channels,
        output_channels,
        input_depth,
        input_width,
        input_height,
        output_depth,
        output_width,
        output_height,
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
    int64_t stride_depth,
    int64_t stride_width,
    int64_t stride_height,
    int64_t padding_depth,
    int64_t padding_width,
    int64_t padding_height,
    int64_t output_padding_depth,
    int64_t output_padding_width,
    int64_t output_padding_height,
    int64_t groups
);
"""

# Load the CUDA extension
conv_transpose3d_extension = load_inline(
    name='conv_transpose3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups
        self.bias = bias
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_depth, kernel_width, kernel_height = self.kernel_size
        stride_depth, stride_width, stride_height = self.stride
        padding_depth, padding_width, padding_height = self.padding
        output_padding_depth, output_padding_width, output_padding_height = self.output_padding

        if self.bias:
            bias = torch.nn.Parameter(torch.randn(self.out_channels))
            self.register_parameter('bias', bias)
        else:
            bias = None

        return conv_transpose3d_extension.conv_transpose3d_cuda(
            x,
            self.weight,
            bias,
            stride_depth,
            stride_width,
            stride_height,
            padding_depth,
            padding_width,
            padding_height,
            output_padding_depth,
            output_padding_width,
            output_padding_height,
            self.groups
        )