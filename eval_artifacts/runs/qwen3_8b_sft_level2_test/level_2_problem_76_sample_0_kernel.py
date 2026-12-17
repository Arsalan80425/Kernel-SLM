import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GEMM + Add + ReLU CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_gemm_add_relu_kernel(const float* weight, const float* input, float* output, const float* bias, 
                                          int M, int K, int N) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += input[row * K + k] * weight[k * N];
    }
    val += bias[row];
    output[row * N] = fmaxf(val, 0.0f);
}

torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor weight, torch::Tensor input, torch::Tensor bias) {
    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    const int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_add_relu_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_add_relu_cuda(torch::Tensor weight, torch::Tensor input, torch::Tensor bias);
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
            self.gemm.weight, x, self.bias
        )