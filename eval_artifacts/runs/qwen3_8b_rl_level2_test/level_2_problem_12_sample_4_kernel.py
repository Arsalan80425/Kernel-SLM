import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + Scale + LeakyReLU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_scale_leaky_relu_kernel(const float* A, const float* B, const float* bias, float* C, int M, int K, int N, float multiplier, float negative_slope) {
    extern __shared__ float sdata[];
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = threadIdx.y; k < K; k += blockDim.y) {
        sum += A[row*K + k] * B[k*N + col] * (bias ? bias[k] : 1.0f);
    }
    sdata[threadIdx.y] = sum;
    __syncthreads();

    for (int offset = blockDim.y/2; offset > 0; offset >>= 1) {
        if (threadIdx.y < offset) {
            sdata[threadIdx.y] += sdata[threadIdx.y + offset];
        }
        __syncthreads();
    }

    if (threadIdx.y == 0) {
        float val = sdata[0] * multiplier;
        C[row*N + col] = val > 0 ? val : val * negative_slope;
    }
}

torch::Tensor gemm_scale_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    dim3 block(block_size, 1);
    dim3 grid(grid_size, 1);

    size_t shared_mem_size = (block_size/2 + 1) * sizeof(float);
    gemm_scale_leaky_relu_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias ? bias.data_ptr<float>() : nullptr,
        C.data_ptr<float>(),
        M, K, N,
        multiplier, negative_slope
    );

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_scale_leaky_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float multiplier, float negative_slope);
"""

# Load the CUDA extension
leaky_gemm = load_inline(
    name='leaky_gemm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_scale_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return leaky_gemm.gemm_scale_leaky_relu_cuda(
            self.gemm.weight, 
            self.gemm.weight.t(), 
            self.gemm.bias, 
            self.multiplier, 
            self.leaky_relu.negative_slope
        )