import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused linear, ReLU, and division CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_linear_relu_div_kernel(const float* A, const float* B, float* C, float* output, int M, int K, int N, float divisor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int i = idx / N;
    int j = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[i * K + k] * B[k * N + j];
    }

    sum = fmaxf(sum, 0.0f);
    output[idx] = sum / divisor;
}

torch::Tensor fused_linear_relu_div_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor C, float divisor) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());
    int num_elements = M * N;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_linear_relu_div_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        divisor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_relu_div_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor C, float divisor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_relu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_linear_relu_div_cuda(
            self.linear.weight,
            self.linear.bias,
            x,
            self.divisor
        )