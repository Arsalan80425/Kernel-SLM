import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused RMS normalization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void rms_norm_kernel(const float* input, float* output, int batch_size, int features, int spatial_size, float eps) {
    int total_elements = batch_size * spatial_size;
    int idx = blockIdx.x;
    int b = idx / spatial_size;
    int hw = idx % spatial_size;
    int tid = threadIdx.x;

    float sum_sq = 0.0f;

    for (int f = tid; f < features; f += blockDim.x) {
        int input_idx = b * features * spatial_size + f * spatial_size + hw;
        float val = input[input_idx];
        sum_sq += val * val;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    if (tid == 0) {
        sum_sq = block_reduce_sum(sum_sq);
        output[idx] = 1.0f / sqrtf(sum_sq / features + eps);
    }
}

torch::Tensor rms_norm_cuda(torch::Tensor input, float eps) {
    int batch_size = input.size(0);
    int features = input.size(1);
    int spatial_size = input.numel() / (batch_size * features);
    auto output = torch::empty_like(input);

    int total_elements = batch_size * spatial_size;
    const int block_size = 256;
    dim3 grid(total_elements);
    dim3 block(block_size);

    rms_norm_kernel<<<grid, block>>>(input.data_ptr<float>(), output.data_ptr<float>(), batch_size, features, spatial_size, eps);
    return output;
}
"""

cpp_src = """
torch::Tensor rms_norm_cuda(torch::Tensor input, float eps);
"""

# Compile and load the CUDA extension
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