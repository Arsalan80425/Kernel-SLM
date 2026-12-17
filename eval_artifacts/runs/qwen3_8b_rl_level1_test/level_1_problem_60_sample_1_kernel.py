import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(const float* input, float* output,
                              int N, int C_in, int H_in, int W_in, int D_in,
                              int C_out, int H_out, int W_out, int D_out,
                              int kernel_D, int kernel_H, int kernel_W,
                              int stride_D, int stride_H, int stride_W,
                              int padding_D, int padding_H, int padding_W,
                              int dilation_D, int dilation_H, int dilation_W,
                              int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out * D_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out * D_out);
    int remaining = idx % (C_out * H_out * W_out * D_out);
    int c_out = remaining / (H_out * W_out * D_out);
    remaining %= (H_out * W_out * D_out);
    int d_out = remaining / (W_out * D_out);
    remaining %= (W_out * D_out);
    int w_out = remaining / D_out;
    int h_out = remaining % D_out;

    // Calculate input window indices
    int d_start = d_out * stride_D - padding_D;
    int h_start = h_out * stride_H - padding_H;
    int w_start = w_out * stride_W - padding_W;

    // Apply dilation
    d_start += (d_out * dilation_D) - padding_D;
    h_start += (h_out * dilation_H) - padding_H;
    w_start += (w_out * dilation_W) - padding_W;

    // Check if window is within bounds
    bool valid = true;
    for (int i = 0; i < kernel_D; ++i) {
        if (d_start + i * dilation_D < 0 || d_start + i * dilation_D >= D_in) {
            valid = false;
            break;
        }
    }
    for (int i = 0; i < kernel_H; ++i) {
        if (h_start + i * dilation_H < 0 || h_start + i * dilation_H >= H_in) {
            valid = false;
            break;
        }
    }
    for (int i = 0; i < kernel_W; ++i) {
        if (w_start + i * dilation_W < 0 || w_start + i * dilation_W >= W_in) {
            valid = false;
            break;
        }
    }

    if (!valid) {
        output[idx] = 0.0f;
        return;
    }

    // Compute sum of input window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int d = d_start + kd * dilation_D;
                int h = h_start + kh * dilation_H;
                int w = w_start + kw * dilation_W;
                int input_idx = n * C_in * H_in * W_in * D_in +
                               (c_out * C_in / groups) * H_in * W_in * D_in +
                               h * W_in * D_in +
                               w * D_in +
                               d;
                sum += input[input_idx];
            }
        }
    }

    output[idx] = sum / (kernel_D * kernel_H * kernel_W);
}

torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_D, int kernel_H, int kernel_W,
                          int stride_D, int stride_H, int stride_W,
                          int padding_D, int padding_H, int padding_W,
                          int dilation_D, int dilation_H, int dilation_W,
                          int groups) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int D_in = input.size(4);

    int C_out = C_in / groups;
    int H_out = (H_in + 2 * padding_H - dilation_H * (kernel_H - 1) - kernel_H) / stride_H + 1;
    int W_out = (W_in + 2 * padding_W - dilation_W * (kernel_W - 1) - kernel_W) / stride_W + 1;
    int D_out = (D_in + 2 * padding_D - dilation_D * (kernel_D - 1) - kernel_D) / stride_D + 1;

    auto output = torch::empty({N, C_out, H_out, W_out, D_out}, input.options());

    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in, D_in,
        C_out, H_out, W_out, D_out,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        dilation_D, dilation_H, dilation_W,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_D, int kernel_H, int kernel_W,
                          int stride_D, int stride_H, int stride_W,
                          int padding_D, int padding_H, int padding_W,
                          int dilation_D, int dilation_H, int dilation_W,
                          int groups);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_D, kernel_H, kernel_W = self.conv3d.kernel_size
        stride_D, stride_H, stride_W = self.conv3d.stride
        padding_D, padding_H, padding_W = self.conv3d.padding
        dilation_D, dilation_H, dilation_W = self.conv3d.dilation
        groups = self.conv3d.groups
        return conv3d_cuda.conv3d_cuda(x, kernel_D, kernel_H, kernel_W, stride_D, stride_H, stride_W, padding_D, padding_H, padding_W, dilation_D, dilation_H, dilation_W, groups)