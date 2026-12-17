import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GEMM + sigmoid + scaling + addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_sigmoid_scale_add_kernel(
    const float* weight, const float* bias,
    const float* x, float* output,
    int M, int K, float scaling_factor,
    bool use_bias
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        const float x_k = x[k];
        const float w_k = weight[k * K + (m % K)];
        val += x_k * w_k;
    }

    if (use_bias) val += bias[m % K];

    float sigmoid_val = 1.0f / (1.0f + expf(-val));
    output[m] = (sigmoid_val * scaling_factor) + val;
}

torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    float scaling_factor, bool use_bias
) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    const int block_size = 256;
    const int grid_size = (M + block_size - 1) / block_size;

    fused_gemm_sigmoid_scale_add_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        use_bias ? bias.data_ptr<float>() : nullptr,
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, scaling_factor, use_bias
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_sigmoid_scale_add_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
    float scaling_factor, bool use_bias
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
            x, self.gemm.weight, self.gemm.bias,
            self.scaling_factor, True
        )