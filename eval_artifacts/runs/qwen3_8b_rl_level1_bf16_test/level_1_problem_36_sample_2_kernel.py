import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>

__global__ void rmsnorm_kernel(const float* input, float* output, int num_features, float eps, int total_elements) {
    const int batch = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float sum_sq = 0.0f;
    for (int i = tid; i < num_features; i += stride) {
        const int input_idx = batch * num_features * total_elements + i * total_elements;
        for (int j = 0; j < total_elements; ++j) {
            sum_sq += input[input_idx + j] * input[input_idx + j];
        }
    }

    const float rms = sqrtf(sum_sq / num_features + eps);
    const float inv_rms = 1.0f / rms;

    for (int i = tid; i < num_features; i += stride) {
        const int input_idx = batch * num_features * total_elements + i * total_elements;
        for (int j = 0; j < total_elements; ++j) {
            output[input_idx + j] = input[input_idx + j] * inv_rms;
        }
    }
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps) {
    const int batch_size = input.size(0);
    const int num_features = input.size(1);
    const int total_elements = input.numel() / (batch_size * num_features);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int grid_size = batch_size;
    rmsnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_features,
        eps,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps);
"""

# Compile and load the CUDA extension
rmsnorm_ext = load_inline(
    name='rmsnorm_ext',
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm_ext.rmsnorm_cuda(x, self.eps)