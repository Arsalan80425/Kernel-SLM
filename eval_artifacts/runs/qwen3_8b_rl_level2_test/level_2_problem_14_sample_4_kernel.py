import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, division, summation, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_gemm_div_sum_scale_kernel(
    const float* A, const float* B, float* C, 
    float scaling_factor, int M, int K, int N) {
    
    extern __shared__ float sdata[];
    
    int batch = blockIdx.x / N;
    int hidden = blockIdx.x % N;
    
    if (batch >= M || hidden >= N) return;
    
    int tid = threadIdx.x;
    int stride = blockDim.x;
    int elements_per_thread = (K + stride - 1) / stride;
    
    float sum = 0.0f;
    for (int i = 0; i < elements_per_thread; ++i) {
        int k_idx = tid + i * stride;
        if (k_idx < K) {
            sum += A[batch * K + k_idx] * B[k_idx * N + hidden];
        }
    }
    sum /= 2.0f;
    
    __shared__ float block_sum[256];
    block_sum[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) block_sum[tid] += block_sum[tid + s];
        __syncthreads();
    }
    
    if (tid == 0) {
        C[batch * N + hidden] = block_sum[0] * scaling_factor;
    }
}

torch::Tensor fused_gemm_div_sum_scale_cuda(
    torch::Tensor A, torch::Tensor B, float scaling_factor,
    int M, int K, int N) {
    
    auto C = torch::empty({M, N}, A.options());
    int block_size = 256;
    dim3 grid(M * N);
    dim3 block(block_size);
    
    size_t shared_mem = block_size * sizeof(float);
    
    fused_gemm_div_sum_scale_kernel<<<grid, block, shared_mem>>>(
        A.const_data_ptr<float>(),
        B.const_data_ptr<float>(),
        C.mutable_data_ptr<float>(),
        scaling_factor,
        M, K, N
    );
    
    return C;
}
"""

cpp_src = """
torch::Tensor fused_gemm_div_sum_scale_cuda(
    torch::Tensor A, torch::Tensor B, float scaling_factor,
    int M, int K, int N);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_div_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        A = x
        B = self.weight
        M = x.size(0)
        K = x.size(1)
        N = self.weight.size(0)
        return fused_ops.fused_gemm_div_sum_scale_cuda(
            A, B, self.scaling_factor, M, K, N
        )