import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d and Pooling
source = """
#include <torch/extension.h>

__global__ void fused_convtranspose_pool_kernel(
    const float* input, const float* weight, float* output,
    int N, int C_in, int H_in, int W_in, int C_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation, int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * H_out * W_out) return;

    int n = index / (C_out * H_out * W_out);
    int remainder = index % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in = c_out * C_in / C_out;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh * dilation;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_start + kw * dilation;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = ((n * C_in + c_in) * H_in + h_in) * W_in + w_in;
            sum += input[input_idx] * weight[(c_out * C_in / C_out) * kernel_size * kernel_size + kh * kernel_size + kw];
        }
    }
    output[index] = sum;
}

torch::Tensor fused_convtranspose_pool_cuda(
    torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int dilation, int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());
    int num_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_convtranspose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out,
        kernel_size, stride, padding, dilation, groups
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_convtranspose_pool_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int dilation, int groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_convtranspose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.convtranspose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_convtranspose_pool_cuda(
            x, 
            self.convtranspose.weight, 
            self.convtranspose.kernel_size[0], 
            self.convtranspose.stride[0], 
            self.convtranspose.padding[0], 
            self.convtranspose.dilation[0], 
            self.convtranspose.groups
        )