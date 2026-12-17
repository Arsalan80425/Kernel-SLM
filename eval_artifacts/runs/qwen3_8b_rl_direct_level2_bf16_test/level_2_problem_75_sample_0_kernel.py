import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + GroupNorm + Min + Bias CUDA kernel
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_min(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
    val = warp_reduce_min(val);
    return val;
}

__global__ void fused_gemm_groupnorm_min_bias_kernel(
    const float* weight, const float* bias, const float* input,
    float* output, int M, int K, int N, int G, int C_per_group
) {
    int n = blockIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    int h = blockIdx.z * blockDim.z + threadIdx.z;

    if (n >= M || c >= N || h >= C_per_group) return;

    int group_idx = c / C_per_group;
    int group_size = C_per_group;

    float sum_sq = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int input_idx = n * K * N + k * N * C_per_group + c * C_per_group + h;
        float val = input[input_idx];
        sum_sq += val * val;
    }

    sum_sq = block_reduce_sum(sum_sq);

    float inv_std = 1.0f / sqrtf(sum_sq / group_size + 1e-5f);

    float min_val = INFINITY;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int input_idx = n * K * N + k * N * C_per_group + c * C_per_group + h;
        float val = input[input_idx];
        min_val = fminf(min_val, val);
    }

    min_val = block_reduce_min(min_val);

    float result = (min_val - min_val) * inv_std + bias[group_idx * N + c];

    output[n * N * C_per_group + c * C_per_group + h] = result;
}

torch::Tensor fused_gemm_groupnorm_min_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int G, int C_per_group
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = input.size(2);
    int H = input.size(3);

    auto output = torch::empty({M, N, C_per_group, H}, input.options());

    dim3 grid(M, N, H);
    dim3 block(256, 1, 1);

    fused_gemm_groupnorm_min_bias_kernel<<<grid, block>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(), input.data_ptr<float>(),
        output.data_ptr<float>(), M, K, N, G, C_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_groupnorm_min_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int G, int C_per_group);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_groupnorm_min_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_groupnorm_min_bias_cuda(
            x, self.gemm.weight, self.bias, self.group_norm.num_groups, self.group_norm.num_channels
        )