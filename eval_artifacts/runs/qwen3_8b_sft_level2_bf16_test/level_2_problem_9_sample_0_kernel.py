import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused linear, subtract, multiply, and ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_act_kernel(const float* input, const float* weight, const float* bias, 
                                float subtract_val, float multiply_val, float* output,
                                int M, int K, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;

    float val = 0.0f;
    for (int k = 0; k < K; ++k) {
        val += input[row * K + k] * weight[k * N + col];
    }
    val += bias[col];
    val -= subtract_val;
    val *= multiply_val;
    val = fmaxf(0.0f, val);
    output[row * N + col] = val;
}

torch::Tensor fused_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                            float subtract_val, float multiply_val) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = (M + block_size - 1) / block_size;

    fused_act_kernel<<<grid_size, block_size>>>(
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
torch::Tensor fused_act_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                            float subtract_val, float multiply_val);
"""

# Load the CUDA extension
fused_act = load_inline(
    name='fused_act',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_act.fused_act_cuda(x, self.linear.weight, self.linear.bias,
                                        self.subtract_value, self.multiply_value)