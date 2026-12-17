import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused GroupNorm+Swish and Multiply+Swish operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void group_norm_swish_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int num_groups,
    int group_size,
    int out_features,
    float eps
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_groups * out_features) return;

    int group_idx = tid / out_features;
    int feature_idx = tid % out_features;

    int batch_size = input->size(0);
    int group_offset = group_idx * batch_size * group_size;
    int feature_offset = feature_idx * batch_size;

    const float* group_input = input + group_offset + feature_offset;
    float* group_output = output + group_offset + feature_offset;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < batch_size; ++i) {
        float x = group_input[i * group_size];
        sum += x;
        sum_sq += x * x;
    }

    float mean = sum / batch_size;
    float var = sum_sq / batch_size - mean * mean;
    float inv_std = rsqrtf(var + eps);

    for (int i = 0; i < batch_size; ++i) {
        float x = group_input[i * group_size];
        float normalized = (x - mean) * inv_std;
        normalized = normalized * weight[feature_idx] + bias[feature_idx];
        group_output[i * group_size] = normalized * sigmoidf(normalized);
    }
}

torch::Tensor group_norm_swish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int num_groups,
    float eps
) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    int batch_size = input.size(0);
    int out_features = input.size(1);
    TORCH_CHECK(out_features % num_groups == 0, "out_features must be divisible by num_groups");
    int group_size = out_features / num_groups;

    auto output = torch::empty_like(input);
    int num_elements = num_groups * out_features;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    group_norm_swish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        num_groups,
        group_size,
        out_features,
        eps
    );

    return output;
}

__global__ void multiply_swish_kernel(
    const float* input,
    const float* weight,
    float* output,
    int out_features
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= out_features) return;

    float x = input[tid];
    float w = weight[tid];
    output[tid] = x * w * sigmoidf(x * w);
}

torch::Tensor multiply_swish_cuda(
    torch::Tensor input,
    torch::Tensor weight
) {
    TORCH_CHECK(input.dim() == 1, "Input must be 1D");
    TORCH_CHECK(weight.dim() == 1, "Weight must be 1D");
    TORCH_CHECK(input.size(0) == weight.size(0), "Input and weight dimensions must match");

    auto output = torch::empty_like(input);
    int out_features = input.size(0);
    const int block_size = 256;
    int grid_size = (out_features + block_size - 1) / block_size;

    multiply_swish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        out_features
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_swish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, float eps);
torch::Tensor multiply_swish_cuda(torch::Tensor input, torch::Tensor weight);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_swish_cuda', 'multiply_swish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))

    def forward(self, x):
        x = fused_ops.group_norm_swish_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps
        )
        x = fused_ops.multiply_swish_cuda(x, self.multiply_weight)
        return x