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
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int d_out = (b * stride + c_out * stride + padding - c_in * dilation - kernel_d + output_padding) / stride;
    int h_out = (b * stride + c_out * stride + padding - c_in * dilation - kernel_h + output_padding) / stride;
    int w_out = (b * stride + c_out * stride + padding - c_in * dilation - kernel_w + output_padding) / stride;

    for (int d_in = 0; d_in < kernel_d; ++d_in) {
        int d_start = d_out * stride - padding + d_in * dilation;
        if (d_start < 0 || d_start >= input.size(2)) continue;

        for (int h_in = 0; h_in < kernel_h; ++h_in) {
            int h_start = h_out * stride - padding + h_in * dilation;
            if (h_start < 0 || h_start >= input.size(3)) continue;

            for (int w_in = 0; w_in < kernel_w; ++w_in) {
                int w_start = w_out * stride - padding + w_in * dilation;
                if (w_start < 0 || w_start >= input.size(4)) continue;

                int input_idx = b * in_channels * input.size(2) * input.size(3) * input.size(4) +
                                c_in * input.size(2) * input.size(3) * input.size(4) +
                                d_start * input.size(3) * input.size(4) +
                                h_start * input.size(4) +
                                w_start;

                if (input_idx >= input.numel()) continue;

                int weight_idx = c_out * in_channels / groups * kernel_size * kernel_size * kernel_size +
                                 c_in % groups * kernel_size * kernel_size * kernel_size +
                                 d_in * kernel_size * kernel_size +
                                 h_in * kernel_size +
                                 w_in;

                output[idx] += input[input_idx] * weight[weight_idx];
            }
        }
    }
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    auto output = torch::empty({batch_size, out_channels, input.size(2) + 2*padding + output_padding - dilation*(kernel_size-1), 
                               input.size(3) + 2*padding + output_padding - dilation*(kernel_size-1), 
                               input.size(4) + 2*padding + output_padding - dilation*(kernel_size-1)}, input.options());

    int num_blocks = (batch_size * out_channels + 256 - 1) / 256;
    int threads_per_block = 256;

    conv_transpose3d_kernel<<<num_blocks, threads_per_block>>>(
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
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding, int dilation, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                                                stride=stride, padding=padding, output_padding=output_padding, 
                                                dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0],
            self.conv_transpose3d.groups
        )