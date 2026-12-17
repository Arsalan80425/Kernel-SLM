import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Swish + GroupNorm + HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_activations_kernel(const float* input, float* output, 
                                         int N, int G, int C_prime, int H_prime, int W_prime) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * C_prime * H_prime * W_prime) return;

    // Calculate 5D indices
    int n = idx / (G * C_prime * H_prime * W_prime);
    int g = (idx / (C_prime * H_prime * W_prime)) % G;
    int c = (idx / (H_prime * W_prime)) % C_prime;
    int h = (idx / W_prime) % H_prime;
    int w = idx % W_prime;

    // Swish activation
    float x = input[idx];
    float swish = x * (1.0f / (1.0f + expf(-x)));

    // GroupNorm calculation
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = 0; i < H_prime * W_prime; ++i) {
        int idx_in_group = idx + (i * G * C_prime * H_prime * W_prime);
        sum += input[idx_in_group];
        sum_sq += input[idx_in_group] * input[idx_in_group];
    }

    float mean = sum / (H_prime * W_prime);
    float var = (sum_sq / (H_prime * W_prime)) - (mean * mean);
    float inv_std = rsqrtf(var + 1e-5f);

    // Apply normalization and HardSwish
    float normalized = (swish - mean) * inv_std;
    float hardswish = normalized * min(max(normalized + 3.0f, 0.0f), 6.0f) / 6.0f;

    output[idx] = hardswish;
}

torch::Tensor fused_activations_cuda(torch::Tensor input, int groups) {
    int N = input.size(0);
    int C_prime = input.size(1);
    int H_prime = input.size(2);
    int W_prime = input.size(3);
    auto output = torch::empty_like(input);
    
    int total_elements = N * groups * C_prime * H_prime * W_prime;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_activations_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, groups, C_prime, H_prime, W_prime
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_cuda(torch::Tensor input, int groups);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activations_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, 
                                               stride=stride, padding=padding)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_activations_cuda(x, self.group_norm.num_groups)
        return x