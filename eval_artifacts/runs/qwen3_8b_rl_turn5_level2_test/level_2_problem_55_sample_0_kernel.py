import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, max pooling, sum, and scaling
source = """
#include <torch/extension.h>

__global__ void fused_matmul_maxpool_sum_scale_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    int batch_size, int in_features, int out_features,
    int kernel_size, float scale_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_features) return;

    int b = idx / out_features;
    int f = idx % out_features;

    // Matmul with bias
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_features; i += blockDim.x) {
        sum += input[b * in_features + i] * weight[i * out_features + f];
    }
    sum += bias[f];

    // Max pooling
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < kernel_size; i += blockDim.x) {
        int pos = f * kernel_size + i;
        if (pos < out_features) {
            max_val = fmaxf(max_val, sum);
        }
    }

    // Sum and scale
    output[idx] = max_val * scale_factor;
}

torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, float scale_factor
) {
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    int total_elements = batch_size * out_features;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_matmul_maxpool_sum_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        batch_size, in_features, out_features,
        kernel_size, scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_maxpool_sum_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, float scale_factor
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
            x, self.matmul.weight, self.matmul.bias,
            self.max_pool.kernel_size[0], self.scale_factor
        )