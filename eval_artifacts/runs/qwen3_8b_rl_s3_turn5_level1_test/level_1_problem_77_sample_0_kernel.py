import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_cuda_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int out_channels,
    int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * out_channels * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (out_channels * D_out * H_out * W_out);
    int remaining = idx % (out_channels * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        for (int kd = 0; kd < kernel_size; ++kd) {
            int d_in = d_start + kd * dilation;
            if (d_in < 0 || d_in >= D) continue;
            for (int kh = 0; kh < kernel_size; ++kh) {
                int h_in = h_start + kh * dilation;
                if (h_in < 0 || h_in >= H) continue;
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int w_in = w_start + kw * dilation;
                    if (w_in < 0 || w_in >= W) continue;
                    int input_idx = n * C * D * H * W + c_in * D * H * W + d_in * H * W + h_in * W + w_in;
                    sum += input[input_idx];
                }
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int out_channels
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Corrected output size calculation
    int D_out = (D - 1) * stride + kernel_size - 2 * padding + dilation;
    int H_out = (H - 1) * stride + kernel_size - 2 * padding + dilation;
    int W_out = (W - 1) * stride + kernel_size - 2 * padding + dilation;

    auto output = torch::empty({N, out_channels, D_out, H_out, W_out}, input.options());
    int total_elements = N * out_channels * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_cuda_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size,
        stride,
        padding,
        dilation,
        out_channels,
        D_out, H_out, W_out
    );
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int out_channels);
"""

# Load the corrected CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(x, self.conv_transpose3d.kernel_size[0], self.conv_transpose3d.stride[0], self.conv_transpose3d.padding[0], self.conv_transpose3d.dilation[0], self.conv_transpose3d.out_channels)