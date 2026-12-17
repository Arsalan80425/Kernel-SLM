import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused RMSNorm
source = """
#include <torch/extension.h>

__global__ void rms_norm_kernel(const float* input, float* output, int num_elements, int feature_dim, float eps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    const int C = feature_dim;
    const int N = num_elements / C;

    const float* x = input + idx;
    float sum_sq = 0.0f;

    // Compute mean of x^2
    for (int c = 0; c < C; ++c) {
        sum_sq += x[c * N] * x[c * N];
    }

    // Compute RMS
    const float rms = sqrtf(sum_sq / C + eps);

    // Normalize and write output
    for (int c = 0; c < C; ++c) {
        output[idx + c * N] = x[c * N] / rms;
    }
}

torch::Tensor rms_norm_cuda(torch::Tensor input, int feature_dim, float eps) {
    auto output = torch::empty_like(input);
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    rms_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        feature_dim,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor rms_norm_cuda(torch::Tensor input, int feature_dim, float eps);
"""

# Load the CUDA extension
rms_norm_extension = load_inline(
    name='rms_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['rms_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_extension.rms_norm_cuda(x, self.num_features, self.eps)