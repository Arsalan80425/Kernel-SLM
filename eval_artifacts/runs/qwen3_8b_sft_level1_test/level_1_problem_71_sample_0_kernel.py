import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * out_height * out_width) return;

    // Calculate output indices
    int n = idx / (out_channels * out_height * out_width);
    int c = (idx / (out_height * out_width)) % out_channels;
    int h_out = (idx / out_width) % out_height;
    int w_out = idx % out_width;

    // Calculate input indices
    int c_in = c % in_channels;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Compute sum for this output element
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= in_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= in_width) continue;
            
            int input_idx = n * in_channels * in_height * in_width +
                          c_in * in_height * in_width +
                          h_in * in_width +
                          w_in;
            sum += input[idx] * weight[kh * kernel_size + kw];
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[c];
    }

    // Write output
    output[idx] = sum;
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
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);
    
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);
    int out_height = (in_height + 2 * padding - output_padding) / stride + output_padding;
    int out_width = (in_width + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());

    int total_elements = batch_size * out_channels * out_height * out_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        batch_size,
        in_channels,
        in_height,
        in_width,
        out_channels,
        out_height,
        out_width,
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
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int groups
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups
        )