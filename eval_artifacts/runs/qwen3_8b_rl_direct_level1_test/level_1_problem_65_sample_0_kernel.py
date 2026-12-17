import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;
    int c_in = c_out * in_channels / out_channels;

    int h_out = (b * height_out + c_out * stride_h - c_in * kernel_h + padding_h - output_padding_h) / stride_h;
    int w_out = (b * width_out + c_out * stride_w - c_in * kernel_w + padding_w - output_padding_w) / stride_w;

    float sum = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        int h_in = h_out * stride_h - i * stride_h + c_in * kernel_h - padding_h + output_padding_h;
        if (h_in < 0 || h_in >= height) continue;
        for (int j = 0; j < kernel_w; ++j) {
            int w_in = w_out * stride_w - j * stride_w + c_in * kernel_w - padding_w + output_padding_w;
            if (w_in < 0 || w_in >= width) continue;
            int input_idx = b * in_channels * height * width + c_in * height * width + h_in * width + w_in;
            sum += input[input_idx] * weight[c_out * in_channels * kernel_h * kernel_w + c_in * kernel_h * kernel_w + i * kernel_w + j];
        }
    }
    if (bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int height_out = (height - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int width_out = (width - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>() if bias.defined() else nullptr,
        batch_size,
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.output_padding[1]
        )