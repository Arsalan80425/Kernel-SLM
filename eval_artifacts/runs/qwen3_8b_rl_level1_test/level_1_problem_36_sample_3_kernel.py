import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>

__global__ void rmsnorm_kernel(const float* input, float* output, float eps, int B, int F, int H, int W) {
    int hw = blockIdx.x;
    int h = hw / W;
    int w = hw % W;

    float sum_sq = 0.0f;

    for (int b = 0; b < B; ++b) {
        for (int f = threadIdx.x; f < F; f += blockDim.x) {
            int idx = b * F * H * W + f * H * W + h * W + w;
            float val = input[idx];
            sum_sq += val * val;
        }
    }

    float rms = sqrtf(sum_sq / F + eps);
    __shared__ float shared_rms;
    if (threadIdx.x == 0) {
        shared_rms = rms;
        __syncthreads();
    }
    __syncthreads();

    for (int b = 0; b < B; ++b) {
        for (int f = threadIdx.x; f < F; f += blockDim.x) {
            int idx = b * F * H * W + f * H * W + h * W + w;
            output[idx] = input[idx] / shared_rms;
        }
    }
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int F = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int num_hw = H * W;
    const int block_size = 64;
    int grid_size = num_hw;

    rmsnorm_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        eps,
        B,
        F,
        H,
        W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps);
"""

# Load the CUDA extension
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