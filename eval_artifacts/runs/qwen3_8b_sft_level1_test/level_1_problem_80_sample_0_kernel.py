import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 2D convolution
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output, 
                              int N, int C, int H, int W, int kernel_h, int kernel_w, 
                              int stride_h, int stride_w, int padding_h, int padding_w, 
                              int dilation_h, int dilation_w, int output_h, int output_w, 
                              int C_out, int kernel_h_w, int kernel_w_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * output_h * output_w) return;

    int n = idx / (C_out * output_h * output_w);
    int remaining = idx % (C_out * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    float sum = 0.0f;

    for (int c_in = 0; c_in < C; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_h = h_out + kh * dilation_h - padding_h;
                int input_w = w_out + kw * dilation_w - padding_w;
                if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                    int input_idx = n * C * H * W + c_in * H * W + input_h * W + input_w;
                    int weight_idx = c_in * C_out * kernel_h_w * kernel_w_w + c_out * kernel_h_w * kernel_w_w + kh * kernel_w_w + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, 
                          int padding_h, int padding_w, int dilation_h, int dilation_w) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int C_out = weight.size(0);
    int output_h = (H + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (W + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C_out, output_h, output_w}, input.options());

    int total_elements = N * C_out * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w,
        dilation_h, dilation_w, output_h, output_w,
        C_out, kernel_h * kernel_w, kernel_h * kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, 
                          int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_extension.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )