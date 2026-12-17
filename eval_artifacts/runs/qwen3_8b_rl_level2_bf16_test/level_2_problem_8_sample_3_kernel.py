import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* bias, float divisor, float* output, 
                            int B, int C, int D, int H, int W) {
    int n = blockIdx.x / C;
    int c = blockIdx.x % C;
    int tid = threadIdx.x;
    int num_elements = D * H * W;
    int stride = (num_elements + blockDim.x - 1) / blockDim.x;
    float sum = 0.0f;

    for (int i = tid; i < num_elements; i += stride) {
        int d = i / (H * W);
        int hw = i % (H * W);
        int h = hw / W;
        int w = hw % W;
        
        int idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        sum += (input[idx] / divisor) + bias[c];
    }

    __shared__ float shared[256];
    shared[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }

    if (tid == 0) output[blockIdx.x] = shared[0];
}

torch::Tensor fused_ops(torch::Tensor input, torch::Tensor bias, float divisor) {
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({B, C}, input.options());
    int num_blocks = B * C;
    int threads_per_block = 256;

    fused_kernel<<<num_blocks, threads_per_block>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        divisor,
        output.data_ptr<float>(),
        B, C, D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops(torch::Tensor input, torch::Tensor bias, float divisor);
"""

# Load the CUDA extension
fused_ops_cuda = load_inline(
    name='fused_ops_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops'],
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
        return fused_ops_cuda.fused_ops(x, self.bias, self.divisor)