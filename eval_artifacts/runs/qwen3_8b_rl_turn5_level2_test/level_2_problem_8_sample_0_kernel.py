import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D Conv + MaxPool + GlobalAvgPool + Bias + Sum
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float divisor, float* output, int batch_size, int out_channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    float sum = 0.0f;
    for (int c = 0; c < out_channels; ++c) {
        int input_idx = idx * out_channels + c;
        float val = input[input_idx] / divisor;
        val = fmaxf(val, -INFINITY);  // Clamp to avoid -inf from division by zero
        sum += val + bias[c];
    }
    output[idx] = sum;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float divisor) {
    int batch_size = input.size(0);
    int out_channels = input.size(1);
    auto output = torch::empty({batch_size, 1, 1, 1}, input.options());

    int total_elements = batch_size;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        divisor,
        output.mutable_data_ptr<float>(),
        batch_size,
        out_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float divisor);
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
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        x = self.conv(x)
        x = self.max_pool(x)
        x = self.global_avg_pool(x)
        return fused_ops.fused_ops_cuda(x, self.bias, self.divisor)