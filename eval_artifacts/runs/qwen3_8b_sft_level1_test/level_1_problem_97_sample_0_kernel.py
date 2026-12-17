import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for scaled dot product attention
source = """
#include <torch/extension.h>

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    v = warp_reduce_max(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / 32) ? shared[lane] : -INFINITY;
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
    static __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    v = warp_reduce_sum(v);

    if (lane == 0) {
        shared[wid] = v;
    }
    __syncthreads();

    v = (threadIdx.x < blockDim.x / 32) ? shared[lane] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int batch_size, int num_heads, int sequence_length, int embedding_dim
) {
    int batch = blockIdx.x / num_heads;
    int head = blockIdx.x % num_heads;

    if (batch >= batch_size || head >= num_heads) return;

    const float* Q_ptr = Q + batch * num_heads * sequence_length * embedding_dim + head * sequence_length * embedding_dim;
    const float* K_ptr = K + batch * num_heads * sequence_length * embedding_dim + head * sequence_length * embedding_dim;
    const float* V_ptr = V + batch * num_heads * sequence_length * embedding_dim + head * sequence_length * embedding_dim;
    float* output_ptr = output + batch * num_heads * sequence_length * embedding_dim + head * sequence_length * embedding_dim;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int i = threadIdx.x; i < sequence_length; i += blockDim.x) {
        float q = Q_ptr[i * embedding_dim];
        float k = K_ptr[i * embedding_dim];
        float dot = 0.0f;
        for (int j = 0; j < embedding_dim; ++j) {
            dot += q * k;
        }
        dot = dot * 0.141421356f; // 1/sqrt(1024)
        max_val = fmaxf(max_val, dot);
        sum_val += expf(dot - max_val);
    }

    max_val = block_reduce_max(max_val);
    sum_val = block_reduce_sum(sum_val);
    float softmax = sum_val > 0 ? expf(max_val) / sum_val : 0.0f;

    for (int i = threadIdx.x; i < sequence_length; i += blockDim.x) {
        float dot = 0.0f;
        for (int j = 0; j < embedding_dim; ++j) {
            dot += Q_ptr[i * embedding_dim] * K_ptr[i * embedding_dim];
        }
        dot = dot * 0.141421356f - max_val;
        float attn = expf(dot) * softmax;
        for (int j = 0; j < embedding_dim; ++j) {
            output_ptr[i * embedding_dim + j] = attn * V_ptr[i * embedding_dim + j];
        }
    }
}

torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.dim() == 4 && K.dim() == 4 && V.dim() == 4, "All tensors must be 4D");
    TORCH_CHECK(Q.size(0) == K.size(0) && Q.size(1) == K.size(1) && Q.size(2) == K.size(2) && Q.size(3) == K.size(3),
                "All tensors must have the same shape");
    TORCH_CHECK(Q.size(3) == K.size(3) && Q.size(3) == V.size(3), "Embedding dimension must match");

    int batch_size = Q.size(0);
    int num_heads = Q.size(1);
    int sequence_length = Q.size(2);
    int embedding_dim = Q.size(3);

    torch::Tensor output = torch::empty_like(Q);

    int grid_size = batch_size * num_heads;
    int block_size = 256;

    scaled_dot_product_attention_kernel<<<grid_size, block_size>>>(
        Q.contiguous().data_ptr<float>(),
        K.contiguous().data_ptr<float>(),
        V.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, num_heads, sequence_length, embedding_dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V);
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
        return scaled_dot_product_attention.scaled_dot_product_attention_cuda(Q, K, V)