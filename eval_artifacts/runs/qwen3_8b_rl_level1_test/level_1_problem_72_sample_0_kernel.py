import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int groups,
    bool has_bias,
    const float* bias,
    int input_batch_size,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch_size * output_channels * output_depth * output_height * output_width) return;

    int batch = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int channel = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    int input_c = channel * input_channels / groups;
    int input_d_start = d * stride_depth - padding_depth;
    int input_h_start = h * stride_height - padding_height;
    int input_w_start = w * stride_width - padding_width;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_depth; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= input_depth) continue;
        for (int kh = 0; kh < kernel_height; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;
            for (int kw = 0; kw < kernel_width; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;
                int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                input_c * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;
                sum += input[input_idx] * weight[channel * kernel_depth * kernel_height * kernel_width + kd * kernel_height * kernel_width + kh * kernel_width + kw];
            }
        }
    }

    if (has_bias) sum += bias[channel];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t stride_depth, int64_t stride_height, int64_t stride_width,
    int64_t padding_depth, int64_t padding_height, int64_t padding_width,
    int64_t output_padding_depth, int64_t output_padding_height, int64_t output_padding_width,
    int64_t groups
) {
    int input_batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = weight.size(0);
    int kernel_depth = weight.size(2);
    int kernel_height = weight.size(3);
    int kernel_width = weight.size(4);

    int output_depth = (input_depth - 1) * stride_depth + kernel_depth - 2 * padding_depth + output_padding_depth;
    int output_height = (input_height - 1) * stride_height + kernel_height - 2 * padding_height + output_padding_height;
    int output_width = (input_width - 1) * stride_width + kernel_width - 2 * padding_width + output_padding_width;

    auto output = torch::empty({input_batch_size, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = input_batch_size * output_channels * output_depth * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    bool has_bias = bias.defined();

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        output_padding_depth, output_padding_height, output_padding_width,
        groups,
        has_bias,
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        input_batch_size,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_channels,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int64_t stride_depth, int64_t stride_height, int64_t stride_width, int64_t padding_depth, int64_t padding_height, int64_t padding_width, int64_t output_padding_depth, int64_t output_padding_height, int64_t output_padding_width, int64_t groups);
"""

conv_transpose3d_cuda = load_inline(
    name='conv_transpose3d_cuda',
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
        return conv_transpose3d_cuda.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.stride[1],
            self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.padding[1],
            self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.output_padding[1],
            self.conv_transpose3d.output_padding[2],
            self.conv_transpose3d.groups
        )