import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for RMSNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = warp_reduce_sum(lane_id < num_warps ? shm[lane_id] : 0.0f);
    return val;
}

__global__ void rmsnorm_kernel(const float* input, float* output, float eps, int features, int batch_size, int dim1, int dim2) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * dim1 * dim2) return;

    const int b = index / (dim1 * dim2);
    const int remainder = index % (dim1 * dim2);
    const int s = remainder / dim2;
    const int c = remainder % dim2;

    float sum = 0.0f;
    for (int f = 0; f < features; ++f) {
        const int input_idx = b * features * dim1 * dim2 + f * dim1 * dim2 + s * dim2 + c;
        const float val = input[input_idx];
        sum += val * val;
    }

    const float rms = sqrtf(block_reduce_sum(sum) / features + eps);
    const int output_idx = b * features * dim1 * dim2 + s * dim2 * features + c * features;
    for (int f = 0; f < features; ++f) {
        output[output_idx + f] = input[output_idx + f] / rms;
    }
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, float eps) {
    const int features = input.size(1);
    const int batch_size = input.size(0);
    const int dim1 = input.size(2);
    const int dim2 = input.size(3);

    torch::Tensor output = torch::empty_like(input);

    const int block_size = 256;
    const int grid_size = batch_size * dim1 * dim2;

    rmsnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        eps,
        features,
        batch_size,
        dim1,
        dim2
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