import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused CUDA kernel for Conv + Min + Tanh operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_tanh_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H, int W, int kernel_size,
    int stride, int padding, int dilation) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H_out * W_out;
    if (idx >= total_elements) return;

    int n = idx / (H_out * W_out);
    int hw = idx % (H_out * W_out);
    int h_out = hw / W_out;
    int w_out = hw % W_out;

    float min_val = INFINITY;
    for (int h_in = h_out * stride - padding; h_in < h_out * stride - padding + kernel_size; h_in += stride) {
        for (int w_in = w_out * stride - padding; w_in < w_out * stride - padding + kernel_size; w_in += stride) {
            int c_in_start = (h_in - padding) / dilation;
            int c_in_end = (h_in + kernel_size - padding) / dilation;
            for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
                int input_idx = n * C * H * W + c_in * H * W + h_in * W + w_in;
                if (input_idx >= N * C * H * W) continue;
                float val = input[input_idx];
                if (val < min_val) min_val = val;
            }
        }
    }

    min_val = min_val + bias[0];

    float tanh_val = tanhf(min_val);
    output[idx] = tanh(tanh_val);
}

torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation) {

    auto input_shape = input.sizes();
    int N = input_shape[0];
    int C = input_shape[1];
    int H = input_shape[2];
    int W = input_shape[3];

    int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - stride) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - stride) / stride + 1;

    auto output = torch::empty({N, 1, H_out, W_out}, input.options());
    int total_elements = N * H_out * W_out;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_min_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W, kernel_size,
        stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        return fused_ops.fused_conv_min_tanh_cuda(
            x, self.conv.weight, self.conv.bias,
            kernel_size, stride, padding, dilation
        )