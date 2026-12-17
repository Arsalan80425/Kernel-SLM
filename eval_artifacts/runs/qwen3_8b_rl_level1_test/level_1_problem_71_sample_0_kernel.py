import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool has_bias,
    const float* bias,
    int H_out_blocks,
    int W_out_blocks
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out_blocks * W_out_blocks) return;

    // Calculate output indices
    int n = idx / (C * H_out_blocks * W_out_blocks);
    int remaining = idx % (C * H_out_blocks * W_out_blocks);
    int c = remaining / (H_out_blocks * W_out_blocks);
    remaining %= (H_out_blocks * W_out_blocks);
    int i_out = remaining / W_out_blocks;
    int j_out = remaining % W_out_blocks;

    int c_per_group = C / groups;
    int g = c / c_per_group;
    int c_in = c % c_per_group;

    float sum = 0.0f;

    // Calculate input indices for each weight element
    for (int ki = 0; ki < kernel_size; ++ki) {
        for (int kj = 0; kj < kernel_size; ++kj) {
            int i_in = i_out * stride - ki + padding;
            int j_in = j_out * stride - kj + padding;

            if (i_in >= 0 && i_in < H_in && j_in >= 0 && j_in < W_in) {
                int input_idx = n * C * H_in * W_in + g * c_per_group * H_in * W_in + c_in * H_in * W_in + i_in * W_in + j_in;
                sum += input[input_idx] * weight[g * c_per_group * kernel_size * kernel_size + c_in * kernel_size * kernel_size + ki * kernel_size + kj];
            }
        }
    }

    // Add bias if present
    if (has_bias) {
        sum += bias[g * c_per_group];
    }

    int output_idx = n * C * H_out * W_out + g * c_per_group * H_out * W_out + c_in * H_out * W_out + i_out * W_out + j_out;
    output[output_idx] = sum;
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
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int kernel_size = weight.size(2);

    int H_out = (H_in + 2 * padding - output_padding) / stride + output_padding;
    int W_out = (W_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_size, stride, padding, output_padding,
        groups, bias.defined(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        H_out / block_size,
        W_out / block_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
conv_transpose2d_cuda = load_inline(
    name='conv_transpose2d_cuda',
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
        return conv_transpose2d_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups
        )