import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear and reduction operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                 int in_features, int out_features, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    // Apply linear layer
    float val = 0.0f;
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        val += input[batch_idx * in_features + i] * weight[i * out_features + batch_idx];
    }
    val += bias[batch_idx];

    // First reduction: sum
    float sum_val = val;
    for (int i = 1; i < out_features; i++) {
        sum_val += val;
    }

    // Second reduction: max
    float max_val = -INFINITY;
    for (int i = 0; i < out_features; i++) {
        max_val = fmaxf(max_val, sum_val);
    }

    // Third reduction: mean
    float mean_val = sum_val / out_features;

    // First logsumexp
    float log_sum = -INFINITY;
    for (int i = 0; i < out_features; i++) {
        log_sum = fmaxf(log_sum, mean_val);
    }
    float log_sum_exp = log_sum + logf(sumf(expf(mean_val - log_sum)));

    // Second logsumexp
    float final_log_sum = -INFINITY;
    for (int i = 0; i < out_features; i++) {
        final_log_sum = fmaxf(final_log_sum, log_sum_exp);
    }
    float final_log_sum_exp = log_sum_exp + logf(sumf(expf(log_sum_exp - final_log_sum)));

    output[batch_idx] = final_log_sum_exp;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    torch::Tensor output = torch::empty({batch_size, 1}, input.options());

    const int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);

    fused_ops_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_features,
        out_features,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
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
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.linear.weight, self.linear.bias)