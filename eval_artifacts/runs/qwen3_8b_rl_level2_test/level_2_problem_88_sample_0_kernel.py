import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void group_norm_swish_multiply_swish_kernel(
    const float* input,
    const float* gamma,
    const float* beta,
    const float* multiply_weight,
    float* output,
    int N, int C, int H, int W, int G, float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * H * W) return;

    int g = (idx / (H * W)) % G;
    int n = idx / (G * H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    int C_group = C / G;
    int c = g * C_group + (idx / (G * H * W)) % C_group;

    float x = input[idx];
    float mean = 0.0f, var = 0.0f;

    // Compute mean and variance for group
    for (int i = 0; i < H * W; ++i) {
        int pos = idx + i * (G * H * W);
        float val = input[pos];
        mean += val;
        var += val * val;
    }
    mean /= H * W;
    var = (var / H * W) - mean * mean;
    var = max(var, eps);

    // Apply group norm
    x = (x - mean) / sqrtf(var);
    x = x * gamma[c] + beta[c];

    // First Swish
    x = x * tanhf(x);

    // Multiply with weight and second Swish
    x *= multiply_weight[c];
    x = x * tanhf(x);

    output[idx] = x;
}

torch::Tensor group_norm_swish_multiply_swish_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor multiply_weight,
    int num_groups,
    float eps
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = num_groups;

    auto output = torch::empty_like(input);
    int total_elements = N * G * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    group_norm_swish_multiply_swish_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        gamma.contiguous().data_ptr<float>(),
        beta.contiguous().data_ptr<float>(),
        multiply_weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, G, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_swish_multiply_swish_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor multiply_weight,
    int num_groups,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_swish_multiply_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        x = self.gemm(x)
        return fused_ops.group_norm_swish_multiply_swish_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.multiply_weight,
            self.group_norm.num_groups,
            self.group_norm.eps
        )