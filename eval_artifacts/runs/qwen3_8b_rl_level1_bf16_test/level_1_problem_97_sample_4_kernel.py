import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for scaled dot product attention
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1)
        v = max(v, __shfl_xor_sync(0xffffffff, v, mask));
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
    for (int mask = 16; mask > 0; mask >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, mask);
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
    float scale,
    int block_size
) {
    const int b = blockIdx.x / H;
    const int h = (blockIdx.x % H);
    const int i = threadIdx.x;
    
    if (b >= B || h >= H || i >= S) return;

    const int Q_idx = b * H * S * D + h * S * D + i * D;
    const int K_idx = b * H * S * D + h * S * D;
    const int V_idx = b * H * S * D + h * S * D;

    float max_val = -INFINITY;
    for (int j = threadIdx.x; j < S; j += block_size) {
        const int k_idx = K_idx + j * D;
        const int q_idx = Q_idx + j * D;
        const int v_idx = V_idx + j * D;
        
        float val = __ldg(Q + q_idx) * __ldg(K + k_idx) * scale;
        max_val = fmaxf(max_val, val);
    }
    
    max_val = block_reduce_max(max_val);
    if (threadIdx.x == 0) {
        atomicExch(output + b * H * S + h * S, max_val);
    }
    
    const float inv_scale = 1.0f / scale;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < S; j += block_size) {
        const int k_idx = K_idx + j * D;
        const int q_idx = Q_idx + j * D;
        const int v_idx = V_idx + j * D;
        
        const float val = __ldg(Q + q_idx) * __ldg(K + k_idx) * inv_scale;
        sum += expf(val - max_val) * __ldg(V + v_idx);
    }
    
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        atomicAdd(output + b * H * S + h * S + 1, sum);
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
    
    torch::Tensor output = torch::zeros({B, H, S}, Q.options());
    const int block_size = 256;
    const dim3 grid(B * H);
    
    scaled_dot_product_attention_kernel<<<grid, block_size>>>(
        Q.contiguous().data_ptr<float>(),
        K.contiguous().data_ptr<float>(),
        V.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        B, H, S, D,
        scale,
        block_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor scaled_dot_product_attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V, float scale);
"""

# Compile and load CUDA extension
scaled_dot_product_extension = load_inline(
    name='scaled_dot_product_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_dot_product_attention_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return scaled_dot_product_extension.scaled_dot_product_attention_cuda(Q, K, V, 1.0f)