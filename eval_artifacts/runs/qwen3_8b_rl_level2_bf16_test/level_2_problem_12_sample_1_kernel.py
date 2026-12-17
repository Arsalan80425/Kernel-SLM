import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM + scale + LeakyReLU CUDA kernel
source = """
#include <torch/extension.h>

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
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__global__ void gemm_leakyrelu_kernel(
    const float *A, const float *B, const float *bias,
    float multiplier, float negative_slope,
    float *output, int M, int K, int N) {
    
    int tile_idx = blockIdx.x;
    int tile_base = tile_idx * 32;
    int row = tile_base / N;
    int col = tile_base % N;

    float sum = 0.0f;
    for (int k = col; k < K; k += N) {
        float a = A[row * K + k];
        float b = B[k * N + col];
        sum += a * b;
    }
    
    float val = sum + bias[row];
    val *= multiplier;
    
    float leaky = val > 0.0f ? val : val * negative_slope;
    output[row * N + col] = leaky;
}

__global__ void gemm_leakyrelu_kernel_with_tile(
    const float *A, const float *B, const float *bias,
    float multiplier, float negative_slope,
    float *output, int M, int K, int N) {
    
    int tile_idx = blockIdx.x;
    int tile_base = tile_idx * 32;
    int row = tile_base / N;
    int col = tile_base % N;

    float sum = 0.0f;
    for (int k = col; k < K; k += N) {
        float a = A[row * K + k];
        float b = B[k * N + col];
        sum += a * b;
    }
    
    float val = sum + bias[row];
    val *= multiplier;
    
    float leaky = val > 0.0f ? val : val * negative_slope;
    output[row * N + col] = leaky;
}

torch::Tensor gemm_leakyrelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias,
                                  float multiplier, float negative_slope) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto output = torch::empty({M, N}, A.options());
    
    int num_tiles = (M * N + 31) / 32;
    dim3 grid(num_tiles);
    dim3 block(32);
    
    gemm_leakyrelu_kernel_with_tile<<<grid, block>>>(
        A.data_ptr<float>(), B.data_ptr<float>(),
        bias.data_ptr<float>(), multiplier, negative_slope,
        output.data_ptr<float>(), M, K, N);
    
    return output;
}
"""

cpp_src = """
torch::Tensor gemm_leakyrelu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias,
                                  float multiplier, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_leakyrelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return fused_ops.gemm_leakyrelu_cuda(
            self.gemm.weight, self.gemm.bias,
            x, self.multiplier, self.leaky_relu.negative_slope
        )