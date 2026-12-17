import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM + sigmoid + scaling + addition CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(
    const float* weight,
    const float* bias,
    const float* x,
    float scaling_factor,
    float* output,
    int M,
    int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;

    int i = idx / K;
    int j = idx % K;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += x[i * K + k] * weight[k * K + j];
    }
    sum += bias[j];

    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
    output[idx] = sigmoid_val * scaling_factor + sum;
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    int block_size = 256;
    int num_blocks = (M * N + block_size - 1) / block_size;

    fused_gemm_sigmoid_scale_add_kernel<<<num_blocks, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        M,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor x,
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