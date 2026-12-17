import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>

__global__ void rmsnorm_kernel(const float* input, float* output, const float* weight, float eps, int num_features, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int feature_idx = idx % num_features;
    int remaining = idx / num_features;

    float sum = 0.0f;
    for (int i = 0; i < num_features; ++i) {
        int input_idx = remaining * num_features + i;
        float val = input[input_idx];
        sum += val * val;
    }

    float rms = sqrtf(sum / num_features + eps);
    output[idx] = input[idx] / rms * weight[feature_idx];
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, torch::Tensor weight, float eps) {
    int num_features = input.size(1);
    int total_elements = input.numel();

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    rmsnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        eps,
        num_features,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor rmsnorm_cuda(torch::Tensor input, torch::Tensor weight, float eps);
"""

# Load the CUDA extension
rmsnorm_extension = load_inline(
    name='rmsnorm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['rmsnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm_extension.rmsnorm_cuda(x, self.weight, self.eps)