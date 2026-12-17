import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for each operation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

// CUDA kernel for element-wise operations
__global__ void elementwise_kernel(const float* input, const float* bias, const float* scale, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] + bias[idx];
        val *= scale[idx];
        output[idx] = 1.0f / (1.0f + expf(-val));
    }
}

// CUDA kernel for group normalization
__global__ void groupnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                 int N, int C, int H, int W, int G, int C_per_group) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * H * W) return;

    // Calculate group and channel indices
    int n = idx / (G * H * W);
    int g = (idx / (H * W)) % G;
    int c = ((idx / W) % C_per_group) + g * C_per_group;
    int h = (idx / W) % H;
    int w = idx % W;

    // Calculate input offset
    int input_offset = n * C * H * W + c * H * W + h * W + w;
    float val = input[input_offset];

    // Load gamma and beta for this group
    float gamma_val = gamma[g * C_per_group];
    float beta_val = beta[g * C_per_group];

    // Compute mean and variance
    float sum = 0.0f, sum_sq = 0.0f;
    for(int i=0; i<C_per_group; ++i) {
        int c_idx = c + i;
        int offset = n * C * H * W + c_idx * H * W + h * W + w;
        sum += input[offset];
        sum_sq += input[offset] * input[offset];
    }
    float mean = sum / C_per_group;
    float variance = (sum_sq - sum*mean) / C_per_group;

    // Apply normalization
    float normalized = (val - mean) / sqrtf(variance + 1e-5);
    output[input_offset] = normalized * gamma_val + beta_val;
}

// C++ wrapper functions
torch::Tensor elementwise_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    elementwise_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}

torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = gamma.size(0);
    int C_per_group = C / G;

    auto output = torch::empty_like(input);
    int num_blocks = (N * G * H * W + 255) / 256;
    groupnorm_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, G, C_per_group
    );
    return output;
}
"""

cpp_src = """
torch::Tensor elementwise_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale);
torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['elementwise_cuda', 'groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = custom_ops.elementwise_cuda(x, self.bias, self.scale)
        x = custom_ops.groupnorm_cuda(x, self.group_norm.weight, self.group_norm.bias)
        return x