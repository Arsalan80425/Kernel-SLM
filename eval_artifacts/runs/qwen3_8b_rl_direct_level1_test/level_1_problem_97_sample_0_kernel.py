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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int batch_size, int num_heads, int sequence_length, int embedding_dim,
    float scale_factor
) {
    const int head_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;

    if (head_idx >= num_heads || batch_idx >= batch_size) {
        return;
    }

    const int head_offset = batch_idx * num_heads + head_idx;
    const float* Q_ptr = Q + head_offset * sequence_length * embedding_dim;
    const float* K_ptr = K + head_offset * sequence_length * embedding_dim;
    const float* V_ptr = V + head_offset * sequence_length * embedding_dim;
    float* output_ptr = output + head_offset * sequence_length * embedding_dim;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int i = threadIdx.x; i < sequence_length; i += blockDim.x) {
        const float q = Q_ptr[i * embedding_dim];
        const float k = K_ptr[i * embedding_dim];
        const float dot = q * k * scale_factor;
        max_val = fmaxf(max_val, dot);
        sum += expf(dot - max_val);
    }

    max_val = block_reduce_max(max_val);
    sum = block_reduce_sum(sum);
    const float log_sum = logf(sum);

    for (int i = threadIdx.x; i < sequence_length; i += blockDim.x) {
        const float q = Q_ptr[i * embedding_dim];
        const float k = K_ptr[i * embedding_dim];
        const float attn = expf((q * k * scale_factor - max_val) - log_sum);
        const float v = V_ptr[i * embedding_dim];
        output_ptr[i * embedding_dim] = attn * v;
    }
}

torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    float scale_factor
) {
    const int batch_size = Q.size(0);
    const int num_heads = Q.size(1);
    const int sequence_length = Q.size(2);
    const int embedding_dim = Q.size(3);

    auto output = torch::empty_like(Q);
    const dim3 grid(num_heads, batch_size);
    const dim3 block(sequence_length);

    scaled_dot_product_attention_kernel<<<grid, block>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, num_heads, sequence_length, embedding_dim,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale_factor);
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
        return scaled_dot_product_attention.scaled_dot_product_attention_cuda(Q, K, V, 1.0 / Q.size(-1) ** 0.5)