import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused RMSNorm
source = """
#include <torch/extension.h>

__global__ void rms_norm_kernel(const float* input, float* output, int B, int F, int S, float eps) {
    int batch = blockIdx.x / S;
    int spatial = blockIdx.x % S;

    int feature_start = threadIdx.x;
    int stride = blockDim.x;

    float sum_sq = 0.0f;

    for (int f = feature_start; f < F; f += stride) {
        int idx = batch * F * S + f * S + spatial;
        sum_sq += input[idx] * input[idx];
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_sum[0] = sqrtf(shared_sum[0] / F + eps);
    }
    __syncthreads();

    for (int f = feature_start; f < F; f += stride) {
        int idx = batch * F * S + f * S + spatial;
        output[idx] = input[idx] / shared_sum[0];
    }
}

torch::Tensor rms_norm_cuda(torch::Tensor input, float eps) {
    int B = input.size(0);
    int F = input.size(1);
    int S = input.numel() / (B * F);

    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = B * S;

    rms_norm_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        B, F, S, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor rms_norm_cuda(torch::Tensor input, float eps);
"""

# Load the CUDA extension
fused_rms_norm = load_inline(
    name='fused_rms_norm',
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
        return fused_rms_norm.rms_norm_cuda(x, self.eps)