import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LayerNorm
source = """
#include <torch/extension.h>

__global__ void layer_norm_kernel(const float *input, float *output, const float *gamma, const float *beta, 
                                  int N, int C, int H, int W, float eps, int total_elements) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_elements) return;

    int n = tid / C;
    int c = tid % C;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute sum and sum_sq for the feature
    for (int i = 0; i < H * W; ++i) {
        int idx = tid + i * C;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / (H * W);
    float var = sum_sq / (H * W) - mean * mean;

    // Apply LayerNorm
    for (int i = 0; i < H * W; ++i) {
        int idx = tid + i * C;
        float normalized = (input[idx] - mean) / sqrtf(var + eps);
        output[idx] = normalized * gamma[c] + beta[c];
    }
}

torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_elements = N * C * H * W;

    auto output = torch::empty_like(input);
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    layer_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W, eps, total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor layer_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Compile and load the CUDA extension
layer_norm_extension = load_inline(
    name='layer_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['layer_norm_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = self.ln.weight
        beta = self.ln.bias
        return layer_norm_extension.layer_norm_cuda(x, gamma, beta, self.ln.eps)