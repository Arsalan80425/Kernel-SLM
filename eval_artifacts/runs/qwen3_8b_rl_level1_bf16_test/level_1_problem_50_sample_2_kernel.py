import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(const float* input, const float* weight, const float* bias, float* output,
                                    int N, int C, int H_in, int W_in, int kernel_H, int kernel_W,
                                    int stride_H, int stride_W, int padding_H, int padding_W,
                                    int output_H, int output_W, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * channels * output_H * output_W) return;

    int n = idx / (channels * output_H * output_W);
    int remainder = idx % (channels * output_H * output_W);
    int c = remainder / (output_H * output_W);
    remainder %= (output_H * output_W);
    int h_out = remainder / output_W;
    int w_out = remainder % output_W;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_H; ++kh) {
        int h_in_start = h_out * stride_H - padding_H + kh;
        if (h_in_start < 0 || h_in_start >= H_in) continue;
        for (int kw = 0; kw < kernel_W; ++kw) {
            int w_in_start = w_out * stride_W - padding_W + kw;
            if (w_in_start < 0 || w_in_start >= W_in) continue;
            int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in_start * W_in + w_in_start;
            int weight_idx = c * kernel_H * kernel_W + kh * kernel_W + kw;
            sum += input[input_idx] * weight[weight_idx];
        }
    }
    output[idx] = sum + bias[c];
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in, kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w,
        H_out, W_out, C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w);
"""

# Load the CUDA extension
conv_cuda = load_inline(
    name='conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)

    def forward(self, x):
        return conv_cuda.conv2d_cuda(
            x, 
            self.conv1.weight, 
            self.conv1.bias,
            self.conv1.kernel_size[0], 
            self.conv1.kernel_size[1],
            self.conv1.stride[0], 
            self.conv1.stride[1],
            self.conv1.padding[0], 
            self.conv1.padding[1]
        )