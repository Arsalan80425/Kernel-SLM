import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>

__global__ void rmsnorm_kernel(const float* input, float* output, int B, int F, int D1, int D2, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * D1 * D2;
    if (idx >= total_elements) return;

    int b = idx / (D1 * D2);
    int remainder = idx % (D1 * D2);
    int d1 = remainder / D2;
    int d2 = remainder % D2;

    float sum_sq = 0.0f;
    for (int f = 0; f < F; ++f) {
        int input_idx = b * F * D1 * D2 + f * D1 * D2 + d1 * D2 + d2;
        sum_sq += input[input_idx] * input[input_idx];
    }

    float rms = sqrtf(sum_sq / F + eps);
    output[idx] = input[idx] / rms;
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps) {
    int B = input.size(0);
    int F = input.size(1);
    int D1 = input.size(2);
    int D2 = input.size(3);
    auto output = torch::empty_like(input);
    int total_elements = B * D1 * D2;
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    rmsnorm_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), B, F, D1, D2, eps);
    return output;
}
"""

cpp_src = """
torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps);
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm_extension.rmsnorm_cuda(x, self.eps)