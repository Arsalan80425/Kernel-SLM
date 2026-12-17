import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + Add + ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_add_relu_kernel(
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    const float* __restrict__ input,
    float* output,
    int M, int K, int N
) {
    extern __shared__ float sdata[];
    
    // Compute row-major index for output
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    // Load weight and bias
    float val = bias[tid];
    sdata[tid] = val;
    __syncthreads();
    
    // Load input and compute dot product
    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += input[i * M] * weight[i * N + tid];
    }
    
    // Apply ReLU and write output
    output[row * N + tid] = fmaxf(sum + sdata[tid], 0.0f);
}

torch::Tensor fused_gemm_add_relu_cuda(
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor input
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    
    auto output = torch::empty({M, N}, input.options());
    int block_size = 32;
    dim3 grid(M);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);
    
    fused_gemm_add_relu_kernel<<<grid, block, shared_mem>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_add_relu_cuda(
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor input
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_add_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_add_relu_cuda(
            self.gemm.weight,
            self.bias,
            x
        )