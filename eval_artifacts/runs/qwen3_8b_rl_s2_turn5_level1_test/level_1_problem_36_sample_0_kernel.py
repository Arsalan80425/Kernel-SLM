import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for RMS normalization
source = """
#include <torch/extension.h>

__global__ void rms_norm_kernel(const float* input, float* output, int batch_size, int features, int dim1, int dim2, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * dim1 * dim2;
    if (idx >= total_elements) return;

    int b = idx / (dim1 * dim2);
    int remainder = idx % (dim1 * dim2);
    int d1 = remainder / dim2;
    int d2 = remainder % dim2;

    float sum_sq = 0.0f;
    for (int f = 0; f < features; ++f) {
        int input_idx = b * features * dim1 * dim2 + f * dim1 * dim2 + d1 * dim2 + d2;
        sum_sq += input[input_idx] * input[input_idx];
    }

    float mean = sum_sq / features;
    float rms = sqrtf(mean + eps);

    for (int f = 0; f < features; ++f) {
        int input_idx = b * features * dim1 * dim2 + f * dim1 * dim2 + d1 * dim2 + d2;
        output[input_idx] = input[input_idx] / rms;
    }
}

torch::Tensor rms_norm_cuda(torch::Tensor input, float eps) {
    int batch_size = input.size(0);
    int features = input.size(1);
    int dim1 = input.size(2);
    int dim2 = input.size(3);

    auto output = torch::empty_like(input);
    int total_elements = batch_size * dim1 * dim2;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    rms_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        features,
        dim1,
        dim2,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor rms_norm_cuda(torch::Tensor input, float eps);
"""

# Load the optimized CUDA extension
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
        return rms_norm_extension.rms_norm_cuda(x, self.eps)