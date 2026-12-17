import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation,
    bool has_bias, const float* bias,
    int kernel_area
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index into N, C_out, H_out, W_out
    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    float sum = 0.0f;

    // Calculate input spatial dimensions
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh * dilation;
            int w_in = w_in_start + kw * dilation;

            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in = c_out * kernel_size * kernel_size + kh * kernel_size + kw;
                sum += input[n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in];
            }
        }
    }

    if (has_bias) sum += bias[c_out];

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    torch::Tensor bias
) {
    int kernel_size = weight.size(2);
    int kernel_area = kernel_size * kernel_size;

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, stride, padding, dilation,
        has_bias, bias.const_data_ptr<float>(),
        kernel_area
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation, bool has_bias, torch::Tensor bias);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.dilation[0],
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([])
        )