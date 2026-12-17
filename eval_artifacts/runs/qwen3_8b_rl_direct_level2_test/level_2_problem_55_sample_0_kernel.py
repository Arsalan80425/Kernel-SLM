import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for matmul, max pooling, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_matmul_maxpool_sum_scale_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_features,
    int out_features,
    int kernel_size,
    float scale_factor
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    int tid = threadIdx.x;
    int num_threads = blockDim.x;

    // Load weight and bias
    float* weight_ptr = weight + batch_idx * in_features * out_features;
    float* bias_ptr = bias + batch_idx * out_features;

    // Compute matmul with bias
    float val = 0.0f;
    for (int i = tid; i < in_features; i += num_threads) {
        float sum = 0.0f;
        for (int j = 0; j < out_features; j++) {
            sum += input[batch_idx * in_features + i] * weight_ptr[j * in_features + i];
        }
        val += (sum + bias_ptr[j]) * scale_factor;
    }

    // Apply max pooling
    val = fmaxf(val, 0.0f);

    // Write output
    output[batch_idx] = val;
}

torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float scale_factor
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(1);

    auto output = torch::empty({batch_size}, input.options());

    int block_size = 256;
    int grid_size = batch_size;

    fused_matmul_maxpool_sum_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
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
torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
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
    functions=['fused_matmul_maxpool_sum_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_matmul_maxpool_sum_scale_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.max_pool.kernel_size[0],
            self.scale_factor
        )