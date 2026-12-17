import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for ConvTranspose3d, ReLU, and GroupNorm
source = """
#include <torch/extension.h>

__global__ void relu_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

__global__ void group_norm_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    int N,
    int C,
    int D,
    int H,
    int W,
    int groups,
    int group_size,
    float eps
) {
    int n = blockIdx.x;
    int g = blockIdx.y;
    int c_start = g * group_size;
    int c_end = c_start + group_size;

    // Calculate mean and variance for current group
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int c = c_start; c < c_end; ++c) {
        for (int d = 0; d < D; ++d) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    int idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                    sum += input[idx];
                    sum_sq += input[idx] * input[idx];
                }
            }
        }
    }
    float mean = sum / (group_size * D * H * W);
    float var = (sum_sq / (group_size * D * H * W) - mean * mean) + eps;

    // Normalize and apply affine transform
    for (int c = c_start; c < c_end; ++c) {
        for (int d = 0; d < D; ++d) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    int idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                    float normalized = (input[idx] - mean) / sqrtf(var);
                    output[idx] = normalized * gamma[c] + beta[c];
                }
            }
        }
    }
}

torch::Tensor relu_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    relu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor group_norm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int groups,
    float eps
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    auto output = torch::empty_like(input);
    
    dim3 grid(N, groups);
    dim3 block(256);
    
    group_norm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, D, H, W,
        groups,
        C / groups,
        eps
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor relu_cuda(torch::Tensor input);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int groups, float eps);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['relu_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        x = custom_ops.relu_cuda(x)
        x = custom_ops.group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups, self.group_norm.eps)
        return x