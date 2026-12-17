import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + scaling + addition CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M,
    int K,
    int N,
    float scaling_factor,
    bool has_bias
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = M * N;
    
    if (idx >= total_elements) return;
    
    const int n = idx % N;
    const int m = idx / N;
    
    float val = 0.0f;
    const float* weight_ptr = weight + n * K;
    const float* input_ptr = input + m * K;
    
    for (int k = 0; k < K; ++k) {
        val += input_ptr[k] * weight_ptr[k];
    }
    
    if (has_bias) val += bias[n];
    
    val *= scaling_factor;
    val += (val / scaling_factor);  // Add original matmul result
    
    output[idx] = val;
}

torch::Tensor fused_matmul_scale_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    const int M = input.size(0);
    const int K = input.size(1);
    const int N = weight.size(0);
    
    auto output = torch::empty({M, N}, input.options());
    const int total_elements = M * N;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_matmul_scale_add_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M,
        K,
        N,
        scaling_factor,
        true
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scaling_factor
        )