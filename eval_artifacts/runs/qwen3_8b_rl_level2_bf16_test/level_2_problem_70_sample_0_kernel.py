import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM, sigmoid, scaling, and addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M,
    int K,
    int N,
    float scaling_factor,
    float alpha,
    float beta
) {
    const int row = blockIdx.x;
    if (row >= M) return;

    const float* A = input + row * K;
    const float* B = weight;
    float* C = output + row * N;

    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sum += A[k] * B[k * N];
    }

    float val = sum * alpha + beta;
    val = 1.0f / (1.0f + expf(-val));
    val *= scaling_factor;
    val += sum * alpha + beta;

    C[threadIdx.x] = val;
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    float alpha,
    float beta
) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA tensor");
    TORCH_CHECK(bias.is_cuda(), "Bias must be CUDA tensor");

    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    const int grid_size = M;

    fused_gemm_sigmoid_scale_add_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, K, N, scaling_factor, alpha, beta
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    float alpha,
    float beta
);
"""

# Load the CUDA extension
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
            self.scaling_factor,
            1.0,
            0.0
        )