import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + Sigmoid + Scaling + Residual Add
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(
    const float* weight, const float* bias,
    const float* input, float* output,
    float scaling_factor,
    int M, int K, int N
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float sum = 0.0f;

    // Part 1: GEMM (with bias)
    for (int k = 0; k < K; ++k) {
        float val = input[row * K + k];
        sum += val * weight[k * N + col] + bias[col];
    }

    // Part 2: Sigmoid, Scale, Add
    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
    output[row * N + col] = sigmoid_val * scaling_factor + sum;
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(weight.size(1) == input.size(1), "Input and weight dimensions mismatch");
    TORCH_CHECK(bias.size(0) == weight.size(0), "Bias and weight dimensions mismatch");

    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const float *weight_ptr = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    const float *input_ptr = input.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_sigmoid_scale_add_kernel<<<grid_size, block_size>>>(
        weight_ptr, bias_ptr,
        input_ptr, output_ptr,
        scaling_factor,
        M, K, N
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