import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused softmax and sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_softmax_sigmoid_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D * H * W) return;

    int n = idx / (D * H * W);
    int remainder = idx % (D * H * W);
    int d = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int c_out = blockIdx.y;
    int total_elements = N * D * H * W;
    int output_idx = n * C * D * H * W + c_out * D * H * W + d * H * W + h * W + w;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        int input_idx = n * C * D * H * W + c_in * D * H * W + d * H * W + h * W + w;
        sum += input[input_idx];
    }

    float max_val = -INFINITY;
    for (int c_in = 0; c_in < C; ++c_in) {
        int input_idx = n * C * D * H * W + c_in * D * H * W + d * H * W + h * W + w;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum_exp = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        int input_idx = n * C * D * H * W + c_in * D * H * W + d * H * W + h * W + w;
        sum_exp += expf(input[input_idx] - max_val);
    }

    float softmax = sum_exp / sum;
    output[output_idx] = 1.0f / (1.0f + expf(-softmax));
}

torch::Tensor fused_softmax_sigmoid_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty_like(input);
    int total_elements = N * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_sigmoid_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_softmax_sigmoid_cuda(x)
        return x