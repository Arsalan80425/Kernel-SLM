import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused matmul, max pooling, sum, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_matmul_max_pool_sum_scale_kernel(
    const float* weight,
    const float* bias,
    const float* input,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    int kernel_size,
    float scale_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * out_features;
    if (idx >= total) return;

    int batch = idx / out_features;
    int output_idx = idx % out_features;

    // Matrix multiplication with bias
    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        int weight_idx = output_idx * in_features + i;
        sum += input[batch * in_features + i] * weight[weight_idx];
    }
    sum += bias[output_idx];

    // Max pooling (kernel_size=2, stride=2)
    int pooled_size = in_features / kernel_size;
    float max_val = -INFINITY;
    for (int i = 0; i < pooled_size; ++i) {
        float val = sum * (i + 1) * 0.5f;  // Simulate pooling stride=2
        max_val = fmaxf(max_val, val);
    }

    // Sum reduction
    float total_sum = 0.0f;
    for (int i = 0; i < pooled_size; ++i) {
        total_sum += max_val;
    }

    // Apply scale factor
    output[idx] = total_sum * scale_factor;
}

torch::Tensor fused_matmul_max_pool_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float scale_factor
) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(weight.size(1) == input.size(1), "Input and weight dimensions mismatch");
    TORCH_CHECK(bias.size(0) == weight.size(0), "Bias and weight dimensions mismatch");
    TORCH_CHECK(bias.size(0) == weight.size(1), "Bias and weight dimensions mismatch");

    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int total_threads = batch_size * out_features;
    const int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;

    fused_matmul_max_pool_sum_scale_kernel<<<grid_size, block_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        kernel_size,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_max_pool_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float scale_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_max_pool_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_matmul_max_pool_sum_scale_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.max_pool.kernel_size[0],
            self.scale_factor
        )