import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused linear + activations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_act_kernel(const float* input, float* output, int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < D; ++i) {
        sum += input[idx * D + i];
    }
    float max_val = -INFINITY;
    for (int i = 0; i < D; ++i) {
        max_val = fmaxf(max_val, input[idx * D + i]);
    }
    float sum_exp = 0.0f;
    for (int i = 0; i < D; ++i) {
        sum_exp += expf(input[idx * D + i] - max_val);
    }
    float log_sum_exp = logf(sum_exp) + max_val;

    // First LeakyReLU
    float leaky1 = log_sum_exp > 0 ? log_sum_exp : 0.01f * log_sum_exp;
    // Second LeakyReLU
    float leaky2 = leaky1 > 0 ? leaky1 : 0.01f * leaky1;
    
    // First GELU
    float gelu1 = 0.5f * leaky2 * (1.0f + tanhf(0.7978845608f * (leaky2 + 0.044715f * leaky2 * leaky2 * leaky2)));
    // Second GELU
    float gelu2 = 0.5f * gelu1 * (1.0f + tanhf(0.7978845608f * (gelu1 + 0.044715f * gelu1 * gelu1 * gelu1)));
    
    output[idx] = gelu2;
}

torch::Tensor fused_activation_cuda(torch::Tensor input) {
    int N = input.size(0);
    int D = input.size(1);
    torch::Tensor output = torch::empty(N, input.options());
    
    const int block_size = 256;
    int num_blocks = (N + block_size - 1) / block_size;
    
    fused_act_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_act = load_inline(
    name='fused_act',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = self.linear(x)
        return fused_act.fused_activation_cuda(x)