import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused convolution + pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_pool_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int out_H, int out_W,
    int C_out,
    float* weight, float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out) return;

    int n = idx / C_out;
    int c_out = idx % C_out;

    int c_in = c_out;
    int h_out = blockIdx.y;
    int w_out = blockIdx.z;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    for (int h_in = h_in_start; h_in < h_in_start + kernel_size; ++h_in) {
        for (int w_in = w_in_start; w_in < w_in_start + kernel_size; ++w_in) {
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int input_idx = n * C * H * W + c_in * H * W + h_in * W + w_in;
                float val = input[input_idx];
                val = val * weight[c_in * C_out + c_out];
                val += bias[c_out];
                sum += val;
            }
        }
    }

    output[idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int C_out = weight.size(0);
    int kernel_size_h = kernel_size;
    int kernel_size_w = kernel_size;

    int out_H = (H + 2 * padding - kernel_size_h) / stride + 1;
    int out_W = (W + 2 * padding - kernel_size_w) / stride + 1;

    auto output = torch::empty({N, C_out, out_H, out_W}, input.options());

    dim3 block(256, 1, 1);
    dim3 grid(N * C_out, out_H, out_W);

    fused_conv_pool_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H, W,
        kernel_size, stride, padding,
        out_H, out_W,
        C_out,
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_cuda'],
    verbose=True,
)

# Define ModelNew with optimized forward
class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        return fused_ops.fused_conv_pool_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            kernel_size,
            stride,
            padding
        )