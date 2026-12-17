import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, Sigmoid, Scaling, and Residual Add
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int M,
    int K,
    int N
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load input row and weight column into shared memory
    int tid = threadIdx.x;
    if (tid < K) {
        sdata[tid] = input[row * K + tid];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += sdata[i] * weight[i * N + tid];
    }
    sum += bias[tid];

    // Compute sigmoid and apply scaling
    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
    output[row * N + tid] = (sigmoid_val * scaling_factor) + sum;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    const int grid_size = M;
    size_t shared_mem_size = block_size * sizeof(float);

    fused_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.scaling_factor
        )