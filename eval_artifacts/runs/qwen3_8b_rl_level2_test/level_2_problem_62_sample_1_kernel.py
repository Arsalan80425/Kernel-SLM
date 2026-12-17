import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused group normalization, leaky ReLU, and sum
source = """
#include <torch/extension.h>

__global__ void fused_gn_leaky_relu_sum_kernel(
    const float* input, float* output,
    int N, int G, int C_prime,
    float eps, float negative_slope,
    int input_stride_n, int input_stride_c,
    int output_stride_n, int output_stride_c
) {
    int group_idx = blockIdx.x / C_prime;
    int n = blockIdx.x % C_prime;
    int c = blockIdx.x % C_prime;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < C_prime; i += blockDim.x) {
        int input_idx = n * input_stride_n + (group_idx * C_prime + i) * input_stride_c;
        sum += input[input_idx];
    }

    float mean = sum / C_prime;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < C_prime; i += blockDim.x) {
        int input_idx = n * input_stride_n + (group_idx * C_prime + i) * input_stride_c;
        sum_sq += (input[input_idx] - mean) * (input[input_idx] - mean);
    }

    float var = sum_sq / C_prime;
    float inv_std = rsqrtf(var + eps);

    for (int i = threadIdx.x; i < C_prime; i += blockDim.x) {
        int input_idx = n * input_stride_n + (group_idx * C_prime + i) * input_stride_c;
        float val = (input[input_idx] - mean) * inv_std;
        val = val > 0 ? val : val * negative_slope;
        val += val;
        int output_idx = n * output_stride_n + (group_idx * C_prime + i) * output_stride_c;
        output[output_idx] = val;
    }
}

torch::Tensor fused_gn_leaky_relu_sum_cuda(
    torch::Tensor input, float eps, float negative_slope
) {
    int N = input.size(0);
    int C = input.size(1);
    int C_prime = C / 32;
    int G = 32;

    auto output = torch::empty_like(input);

    int total_blocks = N * G * C_prime;
    int block_size = 256;

    fused_gn_leaky_relu_sum_kernel<<<total_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, G, C_prime, eps, negative_slope,
        input.stride(0), input.stride(1),
        output.stride(0), output.stride(1)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gn_leaky_relu_sum_cuda(torch::Tensor input, float eps, float negative_slope);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gn_leaky_relu_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        return fused_ops.fused_gn_leaky_relu_sum_cuda(self.gn(x), self.gn.eps, self.leaky_relu.negative_slope)