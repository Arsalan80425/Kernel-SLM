import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise Conv2d + Bias
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int kernel_size,
    int stride,
    int padding,
    int channels,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * H_out * W_out) return;

    int n = idx / (channels * H_out * W_out);
    int c = (idx / (H_out * W_out)) % channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_in = h_out * stride - padding + i;
        int w_in = w_out * stride - padding + i;
        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
            sum += input[n * channels * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in] * weight[c * kernel_size + i];
        }
    }
    output[idx] = sum + (bias ? bias[c] : 0.0f);
}

torch::Tensor fused_conv2d_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    int B = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({B, C, H_out, W_out}, input.options());

    int total_elements = B * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        C,
        H_in,
        W_in,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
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
    functions=['fused_conv2d_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_conv2d_bias_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], device=x.device),
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )