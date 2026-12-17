import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height_out * width_out;
    if (index >= total_elements) return;

    int c = (index / (height_out * width_out)) % groups;
    int g = index / (height_out * width_out * out_channels);
    int h = (index / width_out) % height_out;
    int w = index % width_out;
    int b = index / (height_out * width_out * out_channels);

    int start_h = h * stride - padding;
    int start_w = w * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = start_h + kh;
        if (h_in < 0 || h_in >= height_in) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = start_w + kw;
            if (w_in < 0 || w_in >= width_in) continue;
            int input_idx = b * in_channels * height_in * width_in +
                            c * height_in * width_in +
                            h_in * width_in +
                            w_in;
            float val = input[input_idx];
            sum += val;
        }
    }

    sum *= weight[g * in_channels * kernel_size * kernel_size + c];
    sum += bias[g * out_channels + c];

    output[index] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int in_channels = input.size(1);
    int out_channels = bias.size(0);
    int kernel_size = weight.size(2);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int height_out = (height_in + 2 * padding - output_padding) / stride + output_padding;
    int width_out = (width_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({input.size(0), out_channels, height_out, width_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        input.size(0),
        in_channels,
        out_channels,
        height_in,
        width_in,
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
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int groups);
"""

fused_ops = load_inline(
    name='fused_ops',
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
        return fused_ops.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups
        )