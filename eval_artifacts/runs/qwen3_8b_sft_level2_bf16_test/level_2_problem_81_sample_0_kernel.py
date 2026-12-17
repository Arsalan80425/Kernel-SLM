import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused CUDA kernel for linear + swish + divide + clamp + tanh + clamp
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float* output, int num_elements, int in_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Compute GEMM (linear layer)
        float sum = 0.0f;
        for (int i = 0; i < in_features; ++i) {
            sum += input[idx * in_features + i] * weight[i];
        }
        if (bias) sum += bias[0];

        // Apply all operations sequentially
        float x = sum;
        x = x * 1.0f / (1.0f + expf(-x));  // Swish
        x /= 2.0f;
        x = fmaxf(-1.0f, fminf(x, 1.0f));  // Clamp
        x = tanhf(x);
        x = fmaxf(-1.0f, fminf(x, 1.0f));  // Clamp

        output[idx] = x;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int num_elements = input.size(0);
    int in_features = input.size(1);
    auto output = torch::empty_like(input);
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        in_features
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Compile and load the CUDA extension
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
        return fused_ops.fused_ops_cuda(x, self.gemm.weight, self.gemm.bias)