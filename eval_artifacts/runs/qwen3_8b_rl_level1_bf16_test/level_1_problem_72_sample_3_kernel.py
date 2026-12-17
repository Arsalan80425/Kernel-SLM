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
    int input_batch,
    int input_channels,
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
    int output_padding_depth,
    int output_padding_height,
    int output_padding_width,
    int groups,
    bool has_bias,
    const float* bias,
    int output_batch,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_batch * output_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input indices
    int input_d_start = d * stride_depth - padding_depth;
    int input_h_start = h * stride_height - padding_height;
    int input_w_start = w * stride_width - padding_width;

    int sum = 0.0f;

    for (int g = 0; g < groups; ++g) {
        int input_c_start = c * input_channels / groups + g;
        int input_d_end = input_d_start + kernel_depth;
        int input_h_end = input_h_start + kernel_height;
        int input_w_end = input_w_start + kernel_width;

        for (int kd = input_d_start; kd < input_d_end && kd < input_depth; ++kd) {
            for (int kh = input_h_start; kh < input_h_end && kh < input_height; ++kh) {
                for (int kw = input_w_start; kw < input_w_end && kw < input_width; ++kw) {
                    int input_d = kd;
                    int input_h = kh;
                    int input_w = kw;
                    int input_c = input_c_start;

                    int weight_idx = g * input_channels * kernel_depth * kernel_height * kernel_width +
                                     input_c * kernel_depth * kernel_height * kernel_width +
                                     (kd - input_d_start) * kernel_height * kernel_width +
                                     (kh - input_h_start) * kernel_width +
                                     (kw - input_w_start);

                    int input_idx = n * input_channels * input_depth * input_height * input_width +
                                    input_c * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    if (has_bias) {
        sum += bias[c];
    }

    output[idx] = sum;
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
    int output_padding_depth,
    int output_padding_height,
    int output_padding_width,
    int groups
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = weight.size(0);
    int kernel_depth = weight.size(2);
    int kernel_height = weight.size(3);
    int kernel_width = weight.size(4);

    int output_depth = (input_depth + 2 * padding_depth - kernel_depth + output_padding_depth) / stride_depth + 1;
    int output_height = (input_height + 2 * padding_height - kernel_height + output_padding_height) / stride_height + 1;
    int output_width = (input_width + 2 * padding_width - kernel_width + output_padding_width) / stride_width + 1;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch,
        input_channels,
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
        output_padding_depth,
        output_padding_height,
        output_padding_width,
        groups,
        bias.defined(),
        bias.const_data_ptr<float>(),
        output.size(0),
        output_channels,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_depth, int stride_height, int stride_width, int padding_depth, int padding_height, int padding_width, int output_padding_depth, int output_padding_height, int output_padding_width, int groups);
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
        self.groups = groups
        self.bias = bias
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv_transpose3d.weight
        bias = self.conv_transpose3d.bias if self.bias else torch.empty(0)
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            weight,
            bias,
            self.stride[0],
            self.stride[1],
            self.stride[2],
            self.padding[0],
            self.padding[1],
            self.padding[2],
            self.output_padding[0],
            self.output_padding[1],
            self.output_padding[2],
            self.groups
        )