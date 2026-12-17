```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D ConvTranspose
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool bias,
    const float* bias_ptr,
    int channels_per_group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose 1D index into 5D output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices
    int d_in = (d_out - output_padding) / stride;
    int h_in = (h_out - output_padding) / stride;
    int w_in = (w_out - output_padding) / stride;

    // Check if input indices are valid
    if (d_in < 0 || d_in >= D_in || h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
        output[idx] = 0.0f;
        return;
    }

    // Calculate input channel index
    int c_in = c_out * channels_per_group + (n * C_out + c_out) % groups;

    // Calculate input offset
    int input_idx = n * C * D_in * H_in * W_in + c_in * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in_start = d_in + kd;
        if (d_in_start < 0 || d_in_start >= D_in) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in_start = h_in + kh;
            if (h_in_start < 0 || h_in_start >= H_in) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in_start = w_in + kw;
                if (w_in_start < 0 || w_in_start >= W_in) continue;
                sum += input[n * C * D_in * H_in * W_in + c_in * D_in * H_in * W_in + d_in_start * H_in * W_in + h_in_start * W_in + w_in_start];
            }
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias_ptr[c_out];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool bias,
    torch::Tensor bias_ptr
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = bias ? bias_ptr.size(0) : 0;
    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding + output_padding + 1;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding + 1;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        bias,
        bias_ptr.data_ptr<float>(),
        C / groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups, bool bias, torch::Tensor bias_ptr);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self