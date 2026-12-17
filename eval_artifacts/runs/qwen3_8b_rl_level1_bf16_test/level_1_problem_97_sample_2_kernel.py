import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for scaled dot product attention
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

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
    float eps) {

    const int head_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    if (head_idx >= H || batch_idx >= B) return;

    const int Q_offset = batch_idx * H * S * D + head_idx * S * D;
    const int K_offset = batch_idx * H * S * D + head_idx * S * D;
    const int V_offset = batch_idx * H * S * D + head_idx * S * D;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int s = tid; s < S; s += blockDim.x) {
        const float q = Q[Q_offset + s * D];
        const float k = K[K_offset + s * D];
        const float attn = q * k;

        max_val = fmaxf(max_val, attn);
        sum_val += attn;
    }

    max_val = block_reduce_max(max_val);
    sum_val = block_reduce_sum(sum_val);

    const float log_sum_exp = logf(sum_val + eps);

    for (int s = tid; s < S; s += blockDim.x) {
        const float q = Q[Q_offset + s * D];
        const float k = K[K_offset + s * D];
        const float v = V[V_offset + s * D];
        const float attn = expf(q * k - log_sum_exp - max_val);
        output[batch_idx * H * S * D + head_idx * S * D + s * D] = v * attn;
    }
}

torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    float eps) {

    TORCH_CHECK(Q.dim() == 4, "Q must be 4D (B, H, S, D)");
    TORCH_CHECK(K.dim() == 4, "K must be 4D (B, H, S, D)");
    TORCH_CHECK(V.dim() == 4, "V must be 4D (B, H, S, D)");
    TORCH_CHECK(Q.sizes() == K.sizes(), "Q and K must have matching sizes");
    TORCH_CHECK(Q.sizes() == V.sizes(), "Q and V must have matching sizes");

    const int B = Q.size(0);
    const int H = Q.size(1);
    const int S = Q.size(2);
    const int D = Q.size(3);

    auto output = torch::empty_like(Q);

    const dim3 grid(H, B);
    const dim3 block(256);

    scaled_dot_product_attention_kernel<<<grid, block>>>(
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
torch::Tensor scaled_dot_product_attention_cuda(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    float eps);
"""

# Load the CUDA extension
scaled_dot_product = load_inline(
    name='scaled_dot_product',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_dot_product_attention_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return scaled_dot_product.scaled_dot_product_attention_cuda(Q, K, V, 1e-6)