import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;

    int c_in = c_out * in_channels / out_channels;
    int d_out = (b * in_channels + c_in) / out_channels;
    int h_out = (b * in_channels + c_in) % out_channels;
    int w_out = (b * in_channels + c_in) % out_channels;

    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd * dilation;
        if (d_in < 0 || d_in >= in_channels) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh * dilation;
            if (h_in < 0 || h_in >= in_channels) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw * dilation;
                if (w_in < 0 || w_in >= in_channels) continue;

                int input_idx = b * in_channels * in_channels * in_channels + c_in * in_channels * in_channels + d_in * in_channels + h_in * in_channels + w_in;
                int weight_idx = c_out * in_channels * kernel_size * kernel_size * kernel_size + c_in * kernel_size * kernel_size * kernel_size + kd * kernel_size * kernel_size + kh * kernel_size + kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int d_out = (input.size(2) - 1) * stride + kernel_size - 2 * padding + output_padding;
    int h_out = (input.size(3) - 1) * stride + kernel_size - 2 * padding + output_padding;
    int w_out = (input.size(4) - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, out_channels, d_out, h_out, w_out}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        dilation,
        1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding, int dilation);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                                                stride=stride, padding=padding, output_padding=output_padding, 
                                                dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0]
        )