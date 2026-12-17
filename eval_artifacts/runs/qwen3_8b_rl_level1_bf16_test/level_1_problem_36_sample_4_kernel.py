import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void rmsnorm_kernel(const float *input, float *output, int num_features, float eps, int batch_size, int spatial_size) {
    int batch_idx = blockIdx.x;
    int spatial_idx = threadIdx.x;

    if (batch_idx >= batch_size || spatial_idx >= spatial_size) return;

    float sum_sq = 0.0f;
    for (int f = 0; f < num_features; ++f) {
        int input_idx = batch_idx * num_features * spatial_size + f * spatial_size + spatial_idx;
        sum_sq += input[input_idx] * input[input_idx];
    }

    sum_sq = block_reduce_sum(sum_sq);

    float rms = sqrtf(sum_sq / num_features + eps);
    output[batch_idx * spatial_size + spatial_idx] = rms;
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps) {
    int batch_size = input.size(0);
    int num_features = input.size(1);
    int spatial_size = input.numel() / (batch_size * num_features);
    
    torch::Tensor output = torch::empty({batch_size, spatial_size}, input.options());
    int block_size = 256;
    int grid_size = batch_size;
    
    rmsnorm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        num_features,
        eps,
        batch_size,
        spatial_size
    );
    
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