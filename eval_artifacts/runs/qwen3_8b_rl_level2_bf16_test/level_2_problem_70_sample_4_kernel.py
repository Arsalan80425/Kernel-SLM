import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + Sigmoid + Scaling + Add
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(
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

    // Load weight matrix into shared memory
    const float* w = weight + row * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sdata[i] = w[i];
    }
    __syncthreads();

    // Apply bias and compute intermediate sum
    float sum = bias[row];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += sdata[i] * input[i * N];
    }

    // Compute sigmoid, scale, and add original input
    float val = 1.0f / (1.0f + expf(-sum));
    val *= scaling_factor;
    val += input[row * N];
    output[row * N] = val;
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    int M = bias.size(0);
    int K = input.size(1);
    int N = input.size(0);

    auto output = torch::empty_like(input);
    const int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = K * sizeof(float);

    fused_gemm_sigmoid_scale_add_kernel<<<grid, block, shared_mem>>>(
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
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_sigmoid_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_gemm_sigmoid_scale_add_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias,
            self.scaling_factor
        )