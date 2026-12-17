import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LayerNorm
source = """
#include <torch/extension.h>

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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(v);
}

__global__ void layer_norm_kernel(const float *input, float *output, const float *weight, const float *bias, float eps, int C) {
    const int C_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_warps = blockDim.x / WARP_SIZE;

    const int num_elements = C;
    const int n_per_thread = num_elements / (blockDim.x * num_warps);

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        const float x = input[i];
        sum += x;
        sum_sq += x * x;
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    const float mean = sum / num_elements;
    const float var = (sum_sq / num_elements) - (mean * mean);
    const float inv_std = rsqrtf(var + eps);

    const float *w = weight + C_idx * C;
    const float *b = bias + C_idx * C;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        const float x = input[i];
        const float normalized = (x - mean) * inv_std;
        output[i] = normalized * w[i] + b[i];
    }
}

torch::Tensor layer_norm_cuda(torch::Tensor input, int C, torch::Tensor weight, torch::Tensor bias, float eps) {
    const int N = input.size(0);
    const int H = input.size(2);
    const int W = input.size(3);

    auto output = torch::empty_like(input);
    const int num_blocks = N * H * W;

    const int block_size = 256;
    const int grid_size = num_blocks;

    layer_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        eps,
        C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor layer_norm_cuda(torch::Tensor input, int C, torch::Tensor weight, torch::Tensor bias, float eps);
"""

# Load the CUDA extension
layer_norm_ext = load_inline(
    name='layer_norm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['layer_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape=normalized_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = self.ln.normalized_shape[0]
        return layer_norm_ext.layer_norm_cuda(x, C, self.ln.weight, self.ln.bias, self.ln.eps)