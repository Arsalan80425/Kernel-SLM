import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, Swish, Divide, Clamp, Tanh, and Clamp operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M,
    int K,
    int N,
    bool has_bias
) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load weight and bias
    float* weight_ptr = weight;
    float* bias_ptr = has_bias ? bias : nullptr;

    // Compute GEMM
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float val = input[row * K + k] * weight_ptr[k * N];
        if (has_bias) val += bias_ptr[k];
        sum += val;
    }

    // Apply Swish, Divide, Clamp, Tanh, Clamp
    float x = sum;
    x = x * (1.0f / (1.0f + expf(-x)));  // Swish
    x /= 2.0f;
    x = fminf(fmaxf(x, -1.0f), 1.0f);   // Clamp
    x = tanhf(x);                       // Tanh
    x = fminf(fmaxf(x, -1.0f), 1.0f);   // Clamp

    output[row] = x;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    bool has_bias
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = block_size * sizeof(float);

    fused_ops_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        has_bias
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, bool has_bias);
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
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.gemm.weight,
            self.gemm.bias if self.gemm.bias is not None else torch.tensor([], device=x.device),
            self.gemm.bias is not None
        )