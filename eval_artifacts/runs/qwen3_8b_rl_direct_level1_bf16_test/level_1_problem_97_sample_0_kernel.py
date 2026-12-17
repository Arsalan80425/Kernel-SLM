import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for scaled dot product attention
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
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

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int B, int H, int S, int D,
    float scale
) {
    const int head_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;

    if (head_idx >= H || batch_idx >= B) return;

    const int head_offset = batch_idx * H + head_idx;
    const float* Q_ptr = Q + head_offset * S * D;
    const float* K_ptr = K + head_offset * S * D;
    const float* V_ptr = V + head_offset * S * D;
    float* output_ptr = output + head_offset * S * D;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const float q = Q_ptr[i * D];
        const float k = K_ptr[i * D];
        max_val = fmaxf(max_val, q * k);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const float q = Q_ptr[i * D];
        const float k = K_ptr[i * D];
        const float v = V_ptr[i * D];
        sum += expf((q * k - max_val) * scale) * v;
    }
    sum = block_reduce_sum(sum);

    const float log_sum = logf(sum);
    for (int i = threadIdx.x; i < S; i += blockDim.x) {
        const float q = Q_ptr[i * D];
        const float k = K_ptr[i * D];
        const float v = V_ptr[i * D];
        output_ptr[i * D] = expf((q * k - max_val) * scale) * v * expf(-log_sum);
    }
}

torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    float scale
) {
    const int B = Q.size(0);
    const int H = Q.size(1);
    const int S = Q.size(2);
    const int D = Q.size(3);

    auto output = torch::empty_like(Q);
    const dim3 grid(B, H);
    const dim3 block(S);
    scaled_dot_product_attention_kernel<<<grid, block>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        output.data_ptr<float>(),
        B, H, S, D,
        scale
    );
    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale);
"""

# Load the CUDA extension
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
        return scaled_dot_product_attention.scaled_dot_product_attention_cuda(Q, K, V, 1.0)