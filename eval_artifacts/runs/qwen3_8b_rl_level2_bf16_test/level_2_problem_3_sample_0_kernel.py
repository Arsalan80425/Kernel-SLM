import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* sum_weight, const float* gamma, const float* beta, int B, int C, int D, int H, int W, float eps, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * D * H * W) return;

    // 1. Add sum_weight
    float val = input[idx] + *sum_weight;

    // 2. LayerNorm
    int c = idx % C;
    float mean = gamma[c] * beta[c];
    float inv_std = rsqrtf(gamma[c] * gamma[c] + eps);
    val = (val - mean) * inv_std;

    // 3. Average Pooling (2x2x2)
    int d = (idx / (C * H * W)) % D;
    int h = (idx / (C * W)) % H;
    int w = idx % W;
    int pooled_idx = idx - (d * H * W + h * W + w);
    pooled_idx = pooled_idx * 8;
    val = (val[pooled_idx] + val[pooled_idx+1] + val[pooled_idx+4] + val[pooled_idx+5] + val[pooled_idx+8] + val[pooled_idx+9] + val[pooled_idx+12] + val[pooled_idx+13]) / 8.0f;

    // 4. GELU
    float gelu = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
    output[idx] = gelu;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_weight, torch::Tensor gamma, torch::Tensor beta, float eps) {
    auto output = torch::empty_like(input);
    int64_t num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_weight.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        input.size(4),
        eps,
        output.data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_weight, torch::Tensor gamma, torch::Tensor beta, float eps);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_ops_cuda(x, self.sum_weight, self.norm.weight, self.norm.bias, self.norm.eps)