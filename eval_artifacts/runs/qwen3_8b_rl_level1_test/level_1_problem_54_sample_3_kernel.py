import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused 3D convolution kernel
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(const float* input, const float* weight, float* output, 
                              int N, int C_in, int D_in, int H_in, W_in,
                              int C_out, int D_out, H_out, W_out,
                              int kernel_D, kernel_H, kernel_W,
                              int stride_D, stride_H, stride_W,
                              int padding_D, padding_H, padding_W,
                              int dilation_D, dilation_H, dilation_W,
                              int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window positions
    int d_start = d_out * stride_D - padding_D;
    int h_start = h_out * stride_H - padding_H;
    int w_start = w_out * stride_W - padding_W;

    // Apply dilation
    d_start += (d_out * dilation_D);
    h_start += (h_out * dilation_H);
    w_start += (w_out * dilation_W);

    // Calculate input indices
    int input_d_start = d_start;
    int input_h_start = h_start;
    int input_w_start = w_start;

    // Compute sum over input window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int input_d = input_d_start + kd * dilation_D;
                int input_h = input_h_start + kh * dilation_H;
                int input_w = input_w_start + kw * dilation_W;

                if (input_d >= 0 && input_d < D_in && input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    input_d * H_in * W_in +
                                    input_h * W_in +
                                    input_w;
                    int weight_idx = c_out * C_in / groups * kernel_D * kernel_H * kernel_W +
                                     (c_in / groups) * kernel_D * kernel_H * kernel_W +
                                     kd * kernel_H * kernel_W +
                                     kh * kernel_W +
                                     kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_D, int stride_H, int stride_W,
                          int padding_D, int padding_H, int padding_W, int dilation_D, int dilation_H, int dilation_W, int groups) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int D_out = (D_in + 2 * padding_D - dilation_D * (kernel_D - 1) - 1) / stride_D + 1;
    int H_out = (H_in + 2 * padding_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int W_out = (W_in + 2 * padding_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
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
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_D, int stride_H, int stride_W,
                          int padding_D, int padding_H, int padding_W, int dilation_D, int dilation_H, int dilation_W, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_cuda.conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.stride[0],
            self.conv3d.stride[1],
            self.conv3d.stride[2],
            self.conv3d.padding[0],
            self.conv3d.padding[1],
            self.conv3d.padding[2],
            self.conv3d.dilation[0],
            self.conv3d.dilation[1],
            self.conv3d.dilation[2],
            self.conv3d.groups
        )