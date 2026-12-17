import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int groups,
    int batch_size,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int weight_depth, int weight_height, int weight_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_depth * output_height * output_width) return;

    int batch = idx / (out_channels * output_depth * output_height * output_width);
    int remaining = idx % (out_channels * output_depth * output_height * output_width);
    int channel_group = remaining / (output_depth * output_height * output_width);
    int channel = channel_group % in_channels;
    int group = channel_group / in_channels;
    int output_dhw = remaining % (output_depth * output_height * output_width);
    int output_d = output_dhw / (output_height * output_width);
    int output_hw = output_dhw % (output_height * output_width);
    int output_h = output_hw / output_width;
    int output_w = output_hw % output_width;

    int input_d_start = output_d * stride_depth - padding_depth;
    int input_h_start = output_h * stride_height - padding_height;
    int input_w_start = output_w * stride_width - padding_width;

    int input_d_end = input_d_start + kernel_depth;
    int input_h_end = input_h_start + kernel_height;
    int input_w_end = input_w_start + kernel_width;

    input_d_start = max(input_d_start, 0);
    input_d_end = min(input_d_end, input_depth);
    input_h_start = max(input_h_start, 0);
    input_h_end = min(input_h_end, input_height);
    input_w_start = max(input_w_start, 0);
    input_w_end = min(input_w_end, input_width);

    float sum = 0.0f;
    for (int id = input_d_start; id < input_d_end; ++id) {
        for (int ih = input_h_start; ih < input_h_end; ++ih) {
            for (int iw = input_w_start; iw < input_w_end; ++iw) {
                int input_idx = batch * in_channels * input_depth * input_height * input_width +
                                channel * input_depth * input_height * input_width +
                                id * input_height * input_width +
                                ih * input_width +
                                iw;
                sum += input[input_idx] * weight[group * out_channels * weight_depth * weight_height * weight_width +
                                                channel * weight_depth * weight_height * weight_width +
                                                (id - input_d_start) * weight_height * weight_width +
                                                (ih - input_h_start) * weight_width +
                                                (iw - input_w_start)];
            }
        }
    }
    sum += bias[channel];
    int output_idx = batch * out_channels * output_depth * output_height * output_width +
                     channel * output_depth * output_height * output_width +
                     output_d * output_height * output_width +
                     output_h * output_width +
                     output_w;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int in_channels,
    int out_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int groups
) {
    auto input_shape = input.sizes();
    auto output_shape = input_shape;
    output_shape[2] = output_shape[2] * stride_depth - padding_depth - output_padding_depth;
    output_shape[3] = output_shape[3] * stride_height - padding_height - output_padding_height;
    output_shape[4] = output_shape[4] * stride_width - padding_width - output_padding_width;

    auto output = torch::empty(output_shape, input.options());

    int batch_size = input_shape[0];
    int input_depth = input_shape[2];
    int input_height = input_shape[3];
    int input_width = input_shape[4];
    int output_depth = output_shape[2];
    int output_height = output_shape[3];
    int output_width = output_shape[4];

    int total_elements = batch_size * out_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        output_padding_depth, output_padding_height, output_padding_width,
        groups,
        batch_size,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        weight.size(2), weight.size(3), weight.size(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int in_channels, int out_channels, int kernel_depth, int kernel_height, int kernel_width, int stride_depth, int stride_height, int stride_width, int padding_depth, int padding_height, int padding_width, int output_padding_depth, int output_padding_height, int output_padding_width, int groups);
"""

# Load the CUDA extension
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
            self.conv_transpose3d.in_channels,
            self.conv_transpose3d.out_channels,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.kernel_size[1],
            self.conv_transpose3d.kernel_size[2],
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