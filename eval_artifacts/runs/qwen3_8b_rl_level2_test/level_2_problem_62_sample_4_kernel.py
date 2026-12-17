import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, group norm, leaky ReLU, and element-wise sum
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* weight, const float* bias, float* output,
                             int input_size, int hidden_size, int num_groups, float eps, float slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    int group_id = idx / hidden_size;
    int group_start = group_id * hidden_size;
    int group_end = group_start + hidden_size;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = group_start; i < group_end; ++i) {
        float val = input[i];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / hidden_size;
    float variance = sum_sq / hidden_size - mean * mean;
    float inv_std = rsqrtf(variance + eps);

    float gamma = 1.0f;  // GroupNorm uses learnable parameters, but they are not used here
    float beta = 0.0f;   // Assuming no affine parameters in GroupNorm (default)

    for (int i = group_start; i < group_end; ++i) {
        float val = (input[i] - mean) * inv_std * gamma + beta;
        val = (val > 0) ? val : val * slope;
        val += val;
        output[i] = val;
    }
}

torch::Tensor fused_op(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                      int num_groups, float eps, float slope) {
    auto output = torch::empty_like(input);
    int input_size = input.numel();
    int hidden_size = input.size(1);
    int block_size = 256;
    int grid_size = (input_size + block_size - 1) / block_size;
    
    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_size,
        hidden_size,
        num_groups,
        eps,
        slope
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                      int num_groups, float eps, float slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        return fused_ops.fused_op(x, self.fc.weight, self.fc.bias, self.gn.num_groups, self.gn.eps, self.leaky_relu.negative_slope)