import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void rmsnorm_kernel(const float* input, float* output, int num_features, float eps, int total_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    const int batch = idx / (num_features * 512 * 512);
    const int remainder = idx % (num_features * 512 * 512);
    const int dim1 = remainder / (num_features * 512);
    const int dim2 = remainder % 512;

    float sum = 0.f;
    for (int f = 0; f < num_features; ++f) {
        const int input_idx = batch * num_features * 512 * 512 + f * 512 * 512 + dim1 * 512 + dim2;
        sum += input[input_idx] * input[input_idx];
    }

    const float mean = block_reduce_sum(sum) / num_features;
    const float rms = sqrtf(mean + eps);
    output[idx] = input[idx] / rms;
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, int num_features, float eps) {
    const int total_elements = input.numel();
    const int num_features_input = input.size(1);
    const int dim1 = input.size(2);
    const int dim2 = input.size(3);

    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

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
torch::Tensor rmsnorm_cuda(torch::Tensor input, int num_features, float eps);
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
        return rmsnorm_extension.rmsnorm_cuda(x, self.num_features, self.eps)