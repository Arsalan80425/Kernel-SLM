import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + ReLU + Bias with corrected weight indexing
source = """
#include <torch/extension.h>

__global__ void conv_relu_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        int h_start = h_out * stride_h - kernel_h / 2;
        int w_start = w_out * stride_w - kernel_w / 2;
        for (int i = 0; i < kernel_h; ++i) {
            int h_in = h_start + i;
            for (int j = 0; j < kernel_w; ++j) {
                int w_in = w_start + j;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                    int weight_idx = c_out * (C_in * kernel_h * kernel_w) + c_in * (kernel_h * kernel_w) + i * kernel_w + j;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }
    float val = fmaxf(sum, 0.0f) + bias[c_out * H_out * W_out + h_out * W_out + w_out];
    output[idx] = val;
}

torch::Tensor conv_relu_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in - kernel_h) / stride_h + 1;
    int W_out = (W_in - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_relu_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, kernel_h, kernel_w,
        stride_h, stride_w,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_relu_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the corrected CUDA extension
conv_relu_bias = load_inline(
    name='conv_relu_bias',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_relu_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        return conv_relu_bias.conv_relu_bias_cuda(
            x, self.conv.weight, self.bias, kernel_h, kernel_w, stride_h, stride_w
        )