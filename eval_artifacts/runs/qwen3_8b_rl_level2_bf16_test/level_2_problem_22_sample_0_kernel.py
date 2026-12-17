import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matrix multiplication, scaling, clamping, logsumexp, and Mish
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* matmul_weights, const float* bias, float scale_factor, float clamp_min, float clamp_max, 
                                 float* output, int batch_size, int input_size, int hidden_size) {
    const int row_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (row_idx >= batch_size) return;

    const float* row_weights = matmul_weights + row_idx * input_size;
    const float* row_bias = bias + row_idx * hidden_size;

    float sum = 0.0f;
    for (int i = 0; i < input_size; ++i) {
        sum += row_weights[i] * row_bias[i];
    }

    const float scaled_sum = sum * scale_factor;
    const float clamped_sum = fmaxf(clamp_min, fminf(scaled_sum, clamp_max));
    const float logsumexp_val = logf(1.0f / hidden_size) + logf(clamped_sum);
    const float mish_val = logsumexp_val * (tanh(logsumexp_val * (expf(logsumexp_val) + 1.0f) / 2.0f));
    
    output[row_idx] = logsumexp_val * mish_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor matmul_weights, torch::Tensor bias, float scale_factor, 
                             float clamp_min, float clamp_max, int batch_size, int input_size, int hidden_size) {
    auto output = torch::empty({batch_size, 1}, matmul_weights.options());
    const int block_size = 256;
    const int grid_size = (batch_size + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        matmul_weights.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale_factor,
        clamp_min,
        clamp_max,
        output.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor matmul_weights, torch::Tensor bias, float scale_factor, 
                             float clamp_min, float clamp_max, int batch_size, int input_size, int hidden_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            self.matmul.weight, self.matmul.bias, self.scale_factor,
            self.clamp_min, self.clamp_max,
            x.size(0), self.matmul.weight.size(1), self.matmul.weight.size(0)
        )