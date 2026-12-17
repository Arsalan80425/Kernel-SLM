import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused 3D conv, pooling, and reduction
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float divisor, float* output, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    int c = idx % C;
    int spatial_idx = idx / C;
    int d = spatial_idx % D;
    spatial_idx /= D;
    int h = spatial_idx % H;
    int w = spatial_idx / H;

    float sum_val = 0.0f;
    for (int i = 0; i < 3; ++i) {
        int input_d = d + i;
        int input_h = h + i;
        int input_w = w + i;
        if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
            float val = input[idx * D * H * W + input_d * H * W + input_h * W + input_w];
            val /= divisor;
            sum_val += val;
        }
    }
    output[idx * C + c] = sum_val + bias[c];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float divisor) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C}, input.options());
    int num_elements = N * C;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        output.data_ptr<float>(),
        N,
        C,
        D,
        H,
        W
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
        x = fused_ops.fused_ops_cuda(x, self.bias, self.divisor)
        return x