import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for linear, Swish, bias, and GroupNorm
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_kernel(const float* input, const float* weight, const float* bias, float* output,
                             int batch_size, int in_features, int out_features, int num_groups,
                             int channels_per_group) {
    int batch_idx = blockIdx.x / num_groups;
    int group_idx = blockIdx.x % num_groups;
    int channel_idx = threadIdx.x;

    if (batch_idx >= batch_size || group_idx >= num_groups || channel_idx >= channels_per_group) {
        return;
    }

    // Compute linear output
    float val = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        val += input[batch_idx * in_features + i] * weight[channel_idx * in_features + i];
    }
    val += bias[channel_idx];

    // Apply Swish
    val = val * (1.0f / (1.0f + expf(-val)));

    // Apply GroupNorm
    __shared__ float sum_squares[1024];
    float sum = 0.0f;

    // Compute sum of squares
    for (int i = 0; i < channels_per_group; ++i) {
        int idx = batch_idx * out_features * num_groups + group_idx * channels_per_group + i;
        sum += output[idx] * output[idx];
    }

    // Warp reduction for sum
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += sum_squares[threadIdx.x + s];
        }
        __syncthreads();
        sum_squares[threadIdx.x] = sum;
        sum = sum_squares[threadIdx.x];
        s >>= 1;
    }

    // Compute mean and variance
    float mean = sum / channels_per_group;
    float variance = sum / channels_per_group - mean * mean;

    // Normalize
    output[batch_idx * out_features * num_groups + group_idx * channels_per_group + channel_idx] =
        (val - mean) / sqrtf(variance + 1e-5);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);
    int channels_per_group = out_features / num_groups;

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = batch_size * num_groups;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        num_groups,
        channels_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups);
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
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.matmul.weight, self.bias, self.group_norm.num_groups)