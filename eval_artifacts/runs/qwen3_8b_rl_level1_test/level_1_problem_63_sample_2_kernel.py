import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int C_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in = c_out % C_in;
    int c_out_idx = c_out / C_in;

    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int h_in = h_start + i * dilation;
        for (int j = 0; j < kernel_size; ++j) {
            int w_in = w_start + j * dilation;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[c_out_idx * C_in * kernel_size * kernel_size + c_in * kernel_size * kernel_size + i * kernel_size + j];
            }
        }
    }

    sum += bias[c_out_idx];
    output[idx] = sum;
}

torch::Tensor fused_conv_transpose_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int kernel_size_sq = kernel_size * kernel_size;
    int weight_size = C_out * C_in * kernel_size_sq;

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        H_in,
        W_in,
        kernel_size,
        stride,
        padding,
        dilation,
        C_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias
        )
        self.bias = self.conv_transpose.bias if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_conv_transpose_pool_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.dilation[0]
        )