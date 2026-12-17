import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, division, and GELU operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_linear_div_gelu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int M,
    int K,
    int N,
    float divisor
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= M * N) return;

    int row = idx / N;
    int col = idx % N;

    float val = 0.0f;

    // Load weight and bias into shared memory
    if (tid < K) {
        smem[tid] = weight[row * K + tid];
    }
    __syncthreads();

    // GEMM computation with shared memory
    for (int i = tid; i < K; i += blockDim.x) {
        val += input[row * K + i] * smem[i];
    }
    __syncthreads();

    // Add bias
    val += bias[row];

    // Division and GELU
    float x = val / divisor;
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));

    output[idx] = gelu;
}

torch::Tensor fused_linear_div_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divisor
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    int grid_size = (M * N + block_size - 1) / block_size;

    size_t smem_size = K * sizeof(float);
    fused_linear_div_gelu_kernel<<<grid_size, block_size, smem_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M,
        K,
        N,
        divisor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_div_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float divisor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_div_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_linear_div_gelu_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.divisor
        )