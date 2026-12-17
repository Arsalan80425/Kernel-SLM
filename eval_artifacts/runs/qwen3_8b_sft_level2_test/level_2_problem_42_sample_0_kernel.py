import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output,
                                 int N, int C, int H_in, int W_in, int kernel_size,
                                 int stride, int padding, int output_H, int output_W,
                                 int bias_channels, int bias_height, int bias_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    // ConvTranspose2d
    int input_h_start = (n * C + c) / W_in * stride - padding;
    int input_w_start = (n * C + c) % W_in * stride - padding;
    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int input_h = input_h_start + i;
        for (int j = 0; j < kernel_size; ++j) {
            int input_w = input_w_start + j;
            if (input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                sum += input[input_h * W_in + input_w];
            }
        }
    }

    // Global Average Pooling
    float avg = sum / (kernel_size * kernel_size);

    // Add bias
    avg += bias[c * bias_channels + bias_height * bias_width];

    // Log-sum-exp
    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = input_h_start + i;
            int input_w = input_w_start + j;
            if (input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                max_val = fmaxf(max_val, input[input_h * W_in + input_w]);
            }
        }
    }
    float log_sum = logf(0.0f);
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = input_h_start + i;
            int input_w = input_w_start + j;
            if (input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                log_sum += expf(input[input_h * W_in + input_w] - max_val);
            }
        }
    }
    log_sum = logf(log_sum) + max_val;

    // Sum and Multiply
    float sum_log = log_sum;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = input_h_start + i;
            int input_w = input_w_start + j;
            if (input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                sum_log += expf(input[input_h * W_in + input_w] - max_val);
            }
        }
    }
    sum_log = logf(sum_log) + max_val;
    output[idx] = sum_log * 10.0f;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int output_H = (H_in + 2 * padding - kernel_size) / stride + 1;
    int output_W = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, 1, 1}, input.options());
    int total = N * C;
    int block = 256;
    int grid = (total + block - 1) / block;

    fused_ops_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, kernel_size,
        stride, padding, output_H, output_W,
        bias.size(0), bias.size(1), bias.size(2)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.bias, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0])