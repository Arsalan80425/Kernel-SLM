import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear + element-wise operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract_value,
    float multiply_value,
    float* output,
    int M,
    int K,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;

    int m = idx / N;
    int n = idx % N;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += input[m * K + k] * weight[k * N + n];
    }
    sum += bias[n];
    sum -= subtract_value;
    sum *= multiply_value;
    sum = fmaxf(sum, 0.0f);
    output[m * N + n] = sum;
}

torch::Tensor fused_linear_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    float multiply_value
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    
    auto output = torch::empty({M, N}, input.options());
    
    int num_elements = M * N;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_linear_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        subtract_value,
        multiply_value,
        output.mutable_data_ptr<float>(),
        M,
        K,
        N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    float multiply_value
);
"""

# Load the CUDA extension
fused_linear = load_inline(
    name='fused_linear',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_linear.fused_linear_cuda(
            x,
            self.linear.weight,
            self.linear.bias,
            self.subtract_value,
            self.multiply_value
        )