import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>

__global__ void rms_norm_kernel(const float* input, float* output, int N, int H, int W, float eps, float* sum_sq, int num_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int n = idx / (H * W);
    int remaining = idx % (H * W);
    int h = remaining / W;
    int w = remaining % W;

    float x = input[idx];
    atomicAdd(&sum_sq[h * W + w], x * x);

    output[idx] = x / sqrtf((sum_sq[h * W + w] / num_features) + eps);
}

torch::Tensor rms_norm_cuda(torch::Tensor input, float eps, int num_features) {
    int N = input.size(0);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);
    auto sum_sq = torch::zeros({H, W}, input.options());

    int block_size = 256;
    int num_blocks = (N * H * W + block_size - 1) / block_size;

    rms_norm_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, H, W, eps, sum_sq.data_ptr<float>(), num_features);

    return output;
}
"""

cpp_src = """
torch::Tensor rms_norm_cuda(torch::Tensor input, float eps, int num_features);
"""

# Load the CUDA extension
rms_norm_cuda = load_inline(
    name='rms_norm_cuda',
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
        return rms_norm_cuda.rms_norm_cuda(x, self.eps, self.num_features)