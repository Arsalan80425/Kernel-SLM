import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, max pooling, sum, and scaling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_matmul_maxpool_sum_scale_kernel(
    const float* weight, const float* bias,
    float* output, float scale_factor,
    int M, int K, int N, int S) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * S) return;

    int n = idx / S;
    int s = idx % S;

    // Step 1: Compute matmul (n, s) = sum_k (input[n][k] * weight[k][s]) + bias[s]
    float val = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        int input_idx = n * K + k;
        val += input[input_idx] * weight[k * N + s];
    }
    val += bias[s];

    // Step 2: Max pooling across k (window size S)
    float max_val = -INFINITY;
    for (int k = threadIdx.x; k < S; k += blockDim.x) {
        int input_idx = n * K + (k * K + s) % K;
        float temp = (input_idx < K) ? val : -INFINITY;
        max_val = fmaxf(temp, max_val);
    }
    max_val = warp_reduce_sum(max_val);

    // Step 3: Sum across pooled windows
    float sum_val = 0.0f;
    for (int k = threadIdx.x; k < S; k += blockDim.x) {
        int input_idx = n * K + (k * K + s) % K;
        sum_val += (input_idx < K) ? max_val : 0.0f;
    }
    sum_val = warp_reduce_sum(sum_val);

    // Step 4: Apply scale factor
    output[idx] = sum_val * scale_factor;
}

torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scale_factor, int S) {
    
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    
    auto output = torch::empty({M, N}, input.options());
    int total_elements = N * S;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_matmul_maxpool_sum_scale_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), scale_factor,
        M, K, N, S
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scale_factor, int S);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_maxpool_sum_scale_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_matmul_maxpool_sum_scale_cuda(
            x, self.matmul.weight, self.matmul.bias,
            self.scale_factor, self.max_pool.kernel_size[0]
        )