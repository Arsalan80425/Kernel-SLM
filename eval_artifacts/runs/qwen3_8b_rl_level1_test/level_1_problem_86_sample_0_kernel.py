import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise and pointwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    const float* pointwise_bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int kernel_size, int stride, int padding,
    int H_out, int W_out,
    int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Compute input window coordinates
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    float sum = 0.0f;

    // Apply depthwise convolution
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + (c_out / kernel_size) * H_in * W_in + h_in * W_in + w_in;
                int weight_idx = (c_out % kernel_size) * kernel_size + kh * kernel_size + kw;
                sum += input[input_idx] * depthwise_weights[weight_idx];
            }
        }
    }

    // Apply pointwise convolution
    int pointwise_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[pointwise_idx] = sum * pointwise_weights[c_out] + pointwise_bias[c_out];
}

torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    int C_out = pointwise_weights.size(0);

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_pointwise_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        depthwise_weights.const_data_ptr<float>(),
        pointwise_weights.const_data_ptr<float>(),
        pointwise_bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_size, stride, padding,
        H_out, W_out,
        C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_depthwise_pointwise_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.pointwise.bias,
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0]
        )