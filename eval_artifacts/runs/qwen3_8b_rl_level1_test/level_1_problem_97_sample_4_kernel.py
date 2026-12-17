import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for scaled dot product attention
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V, 
    float* output, int batch_size, int num_heads, 
    int sequence_length, int embedding_dim, 
    float scale) {
    
    int head_idx = blockIdx.x / sequence_length;
    int pos_idx = blockIdx.x % sequence_length;
    
    int b = head_idx / num_heads;
    int h = head_idx % num_heads;
    
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < sequence_length; i += blockDim.x) {
        int k_idx = b * num_heads * sequence_length * embedding_dim + 
                    h * sequence_length * embedding_dim + 
                    i * embedding_dim;
        float dot = 0.0f;
        for (int d = threadIdx.y; d < embedding_dim; d += blockDim.y) {
            int q_idx = b * num_heads * sequence_length * embedding_dim + 
                        h * sequence_length * embedding_dim + 
                        pos_idx * embedding_dim + d;
            int k_idx = b * num_heads * sequence_length * embedding_dim + 
                        h * sequence_length * embedding_dim + 
                        i * embedding_dim + d;
            dot += __ldg(Q + q_idx) * __ldg(K + k_idx);
        }
        max_val = fmaxf(max_val, dot);
    }
    
    max_val = block_reduce_max(max_val);
    
    float sum = 0.0f;
    for (int i = threadIdx.x; i < sequence_length; i += blockDim.x) {
        int k_idx = b * num_heads * sequence_length * embedding_dim + 
                    h * sequence_length * embedding_dim + 
                    i * embedding_dim;
        float dot = 0.0f;
        for (int d = threadIdx.y; d < embedding_dim; d += blockDim.y) {
            int q_idx = b * num_heads * sequence_length * embedding_dim + 
                        h * sequence_length * embedding_dim + 
                        pos_idx * embedding_dim + d;
            int k_idx = b * num_heads * sequence_length * embedding_dim + 
                        h * sequence_length * embedding_dim + 
                        i * embedding_dim + d;
            dot += __ldg(Q + q_idx) * __ldg(K + k_idx);
        }
        sum += expf((dot - max_val) * scale);
    }
    
    sum = block_reduce_sum(sum);
    float softmax_val = sum > 0 ? expf((max_val - max_val) * scale) / sum : 0.0f;
    
    for (int d = threadIdx.x; d < embedding_dim; d += blockDim.x) {
        int v_idx = b * num_heads * sequence_length * embedding_dim + 
                    h * sequence_length * embedding_dim + 
                    pos_idx * embedding_dim + d;
        output[v_idx] = softmax_val * __ldg(V + v_idx);
    }
}

torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale) {
    
    int batch_size = Q.size(0);
    int num_heads = Q.size(1);
    int sequence_length = Q.size(2);
    int embedding_dim = Q.size(3);
    
    auto output = torch::empty_like(Q);
    
    dim3 grid(batch_size * num_heads * sequence_length);
    dim3 block(256, 16);
    
    scaled_dot_product_attention_kernel<<<grid, block>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        num_heads,
        sequence_length,
        embedding_dim,
        scale
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale);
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
        return scaled_dot_product_attention.scaled_dot_product_attention_cuda(Q, K, V, 1.0 / Q.size(-1)**0.5)