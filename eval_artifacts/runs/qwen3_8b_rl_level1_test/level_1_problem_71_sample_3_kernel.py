import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int height_out,
    int width_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * height_out * width_out) return;

    // Calculate output indices
    int n = index / (out_channels * height_out * width_out);
    int remaining = index % (out_channels * height_out * width_out);
    int oc = remaining / (height_out * width_out);
    remaining %= (height_out * width_out);
    int oh = remaining / width_out;
    int ow = remaining % width_out;

    // Calculate input indices
    int ic = oc * in_channels / out_channels;
    int input_h_start = (oh - 1) * stride - padding;
    int input_w_start = (ow - 1) * stride - padding;
    int input_h_end = input_h_start + kernel_size;
    int input_w_end = input_w_start + kernel_size;

    // Clamp input indices to valid range
    input_h_start = max(0, min(input_h_start, height_in - kernel_size));
    input_w_start = max(0, min(input_w_start, width_in - kernel_size));
    input_h_end = min(input_h_start + kernel_size, height_in);
    input_w_end = min(input_w_start + kernel_size, width_in);

    // Compute sum
    float sum = 0.0f;
    for (int kh = input_h_start; kh < input_h_end; ++kh) {
        for (int kw = input_w_start; kw < input_w_end; ++kw) {
            int input_h = kh;
            int input_w = kw;
            int input_ic = ic;
            int weight_oc = oc % groups;
            int weight_ic = input_ic / groups;
            int weight_offset = weight_oc * in_channels * kernel_size * kernel_size + weight_ic * kernel_size * kernel_size + (kh - input_h_start) * kernel_size + (kw - input_w_start);
            int input_offset = n * in_channels * height_in * width_in + input_ic * height_in * width_in + input_h * width_in + input_w;
            sum += input[input_offset] * weight[weight_offset];
        }
    }
    output[index] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int groups = in_channels / out_channels;

    int height_out = (height_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int width_out = (width_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * out_channels * height_out * width_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_in,
        width_in,
        height_out,
        width_out,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_transpose2d_extension = load_inline(
    name='conv_transpose2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_extension.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0]
        )