import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear + element-wise operations
source = """
#include <torch/extension.h>

__global__ void fused_linear_act_kernel(
    const float* input, const float* weight, const float* bias,
    float subtract_val, float multiply_val, float* output,
    int M, int K, int N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = M * N;
    
    if (idx >= total_elements) return;
    
    const int m = idx / N;
    const int n = idx % N;
    
    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += input[m * K + k] * weight[k * N + n];
    }
    val += bias[n];
    val -= subtract_val;
    val *= multiply_val;
    val = fmaxf(val, 0.0f);
    
    output[m * N + n] = val;
}

torch::Tensor fused_linear_act_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float subtract_val, float multiply_val
) {
    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);
    
    auto output = torch::empty({M, N}, input.options());
    
    const int block_size = 256;
    const int grid_size = (M * N + block_size - 1) / block_size;
    
    fused_linear_act_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_val,
        multiply_val,
        output.data_ptr<float>(),
        M, K, N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_act_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float subtract_val, float multiply_val
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_linear_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_linear_act_cuda(
            x, self.linear.weight, self.linear.bias,
            self.subtract_value, self.multiply_value
        )