import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for optimized scaled dot product attention
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void scaled_dot_product_attention_kernel(
    const float *Q, const float *K, const float *V,
    float *output,
    int B, int H, int S, int D,
    float eps
) {
    const int head_batch_idx = blockIdx.x;
    const int batch_head = head_batch_idx / H;
    const int head_idx = head_batch_idx % H;

    const float *Q_ptr = Q + batch_head * H * S * D + head_idx * S * D;
    const float *K_ptr = K + batch_head * H * S * D + head_idx * S * D;
    const float *V_ptr = V + batch_head * H * S * D + head_idx * S * D;
    float *output_ptr = output + batch_head * H * S * D + head_idx * S * D;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const float qk = Q_ptr[i * D] * K_ptr[i * D];
        max_val = fmaxf(max_val, qk);
    }
    max_val = block_reduce_max(max_val);

    const float scale = 1.0f / sqrtf(D);
    const float inv_scale = scale * scale;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const float qk = Q_ptr[i * D] * K_ptr[i * D];
        sum += expf((qk - max_val) * inv_scale);
    }
    sum = block_reduce_sum(sum);
    const float softmax_val = sum > 0 ? expf((max_val - max_val) * inv_scale) / sum : 0.0f;

    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        output_ptr[i * D] = V_ptr[i * D] * softmax_val;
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

    torch::Tensor output = torch::empty_like(Q);
    const int grid_size = B * H;
    const int block_size = 256;
    scaled_dot_product_attention_kernel<<<grid_size, block_size>>>(
        Q.const_data_ptr<float>(),
        K.const_data_ptr<float>(),
        V.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, H, S, D,
        eps
    );
    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float eps);
"""

# Load the CUDA extension
scaled_dot_cuda = load_inline(
    name='scaled_dot_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_dot_product_attention_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return scaled_dot_cuda.scaled_dot_product_attention_cuda(Q, K, V, 1e-6)