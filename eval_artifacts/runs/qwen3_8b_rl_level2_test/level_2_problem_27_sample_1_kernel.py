import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_hardswish_kernel(float *input, float *output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        output[idx] = x * fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) / 6.0f;
    }
}

torch::Tensor fused_hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_hardswish_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

__global__ void fused_hardswish_group_norm_kernel(float *input, float *gamma, float *beta, float *output, int num_elements, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / C;
    int c = idx % C;

    float x = input[idx];
    float g = gamma[c];
    float b = beta[c];

    output[idx] = (x * fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) / 6.0f - b) / g;
}

torch::Tensor fused_hardswish_group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_hardswish_group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        C,
        H,
        W
    );
    return output;
}

__global__ void fused_hardswish_group_norm_mean_kernel(float *input, float *gamma, float *beta, float *output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = idx / C;
    int c = idx % C;

    if (n >= N || c >= C) return;

    float sum = 0.0f;
    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            sum += input[((n * C + c) * H + i) * W + j];
        }
    }

    output[n * C + c] = (sum / (H * W) - beta[c]) / gamma[c];
}

torch::Tensor fused_hardswish_group_norm_mean_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, C}, input.options());

    const int block_size = 256;
    int grid_size = (N * C + block_size - 1) / block_size;
    fused_hardswish_group_norm_mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C,
        H,
        W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_hardswish_cuda(torch::Tensor input);
torch::Tensor fused_hardswish_group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta);
torch::Tensor fused_hardswish_group_norm_mean_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hardswish_cuda', 'fused_hardswish_group_norm_cuda', 'fused_hardswish_group_norm_mean_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_hardswish_cuda(x)
        x = fused_ops.fused_hardswish_group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias)
        x = fused_ops.fused_hardswish_group_norm_mean_cuda(x, self.group_norm.weight, self.group_norm.bias)
        return x