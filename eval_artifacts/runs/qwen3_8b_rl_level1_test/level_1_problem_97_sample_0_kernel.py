import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused scaled_dot_product_attention
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.f);
    return v;
}

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* O,
    int B, int H, int S, int D,
    float eps
) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int s = tid; s < S; s += blockDim.x) {
        float qk = Q[b * H * S * D + h * S * D + s * D] * K[b * H * S * D + h * S * D + s * D];
        max_val = fmaxf(max_val, qk);
        sum += expf(qk - max_val);
    }

    max_val = block_reduce_max(max_val);
    sum = block_reduce_sum(sum);
    float inv_sum = 1.0f / sum;

    for (int s = tid; s < S; s += blockDim.x) {
        float qk = Q[b * H * S * D + h * S * D + s * D] * K[b * H * S * D + h * S * D + s * D];
        float attn = expf(qk - max_val) * inv_sum;
        O[b * H * S * D + h * S * D + s * D] = attn * V[b * H * S * D + h * S * D + s * D];
    }
}

torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    float eps
) {
    const int B = Q.size(0);
    const int H = Q.size(1);
    const int S = Q.size(2);
    const int D = Q.size(3);

    torch::Tensor O = torch::empty_like(Q);
    const int block_size = 256;
    const dim3 grid(B, H);
    scaled_dot_product_attention_kernel<<<grid, block_size>>>(
        Q.const_data_ptr<float>(),
        K.const_data_ptr<float>(),
        V.const_data_ptr<float>(),
        O.mutable_data_ptr<float>(),
        B, H, S, D,
        eps
    );
    return O;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float eps);
"""

# Compile and load the CUDA extension
scaled_dot_product_attention = load_inline(
    name='scaled_dot_product_attention',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_dot_product_attention_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return scaled_dot_product_attention.scaled_dot_product_attention_cuda(Q, K, V, 1e-6)