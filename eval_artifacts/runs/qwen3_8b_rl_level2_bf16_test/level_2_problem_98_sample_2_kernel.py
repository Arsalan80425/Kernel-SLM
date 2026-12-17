import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, avgpool, GELU, scale, and max reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__global__ void fused_ops_kernel(const float* matmul_input, float* output, int batch_size, int out_features, int pool_kernel_size, float scale_factor) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < out_features; i += stride) {
        int idx = row * out_features + i;
        float val = matmul_input[idx];
        sum += val;
        sum_sq += val * val;
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    if (tid == 0) {
        float mean = sum / out_features;
        float var = sum_sq / out_features - mean * mean;
        float inv_std = rsqrtf(var + 1e-8);
        float max_val = -INFINITY;

        for (int i = 0; i < out_features; ++i) {
            float val = matmul_input[row * out_features + i];
            float normalized = (val - mean) * inv_std;
            float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
            float scaled = gelu * scale_factor;
            max_val = max(max_val, scaled);
        }

        output[row] = max_val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor matmul_input, int pool_kernel_size, float scale_factor) {
    int batch_size = matmul_input.size(0);
    int out_features = matmul_input.size(1);
    torch::Tensor output = torch::empty(batch_size, matmul_input.options());

    int block_size = 256;
    fused_ops_kernel<<<batch_size, block_size>>>(
        matmul_input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features,
        pool_kernel_size,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor matmul_input, int pool_kernel_size, float scale_factor);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, pool_kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.avg_pool = nn.AvgPool1d(kernel_size=pool_kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        x = self.matmul(x)
        x = self.avg_pool(x.unsqueeze(1)).squeeze(1)
        return fused_ops.fused_ops_cuda(x, self.avg_pool.kernel_size[0], self.scale_factor)