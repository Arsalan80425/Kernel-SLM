import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in_group = c_out * C_out / groups;
    int kernel_h_start = h_out * stride - padding;
    int kernel_w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = kernel_h_start + kh;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = kernel_w_start + kw;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_in_group * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weight[(c_out % groups) * C_in_group * kernel_size * kernel_size + kh * kernel_size + kw];
        }
    }

    sum += (bias ? bias[c_out % groups] : 0.0f);
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - output_padding) / stride + output_padding;
    int W_out = (W_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int num_blocks = (N * C_out * H_out * W_out + 255) / 256;
    conv_transpose2d_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out,
        kernel_size, stride, padding, output_padding, groups
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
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
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([], dtype=x.dtype),
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups
        )