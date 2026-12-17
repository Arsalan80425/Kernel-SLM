import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for scaled batch normalization
source = """
#include <torch/extension.h>

__global__ void scaled_batchnorm_kernel(
    const float* input, const float* gamma, const float* beta, float* output,
    float mean, float var, int C, int N, int D, int H, int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    int n = idx / C;
    int c = idx % C;
    float val = input[n * C * D * H * W + c];
    val = (val - mean) / sqrtf(var + 1e-5) * gamma[c] + beta[c];
    output[n * C] = val * 2.0f;
}

torch::Tensor scaled_batchnorm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor mean, torch::Tensor var
) {
    auto output = torch::empty({input.size(0), gamma.size(0)}, input.options());
    int C = gamma.size(0);
    int N = input.size(0);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    
    int total_elements = N * C;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    scaled_batchnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        mean.item<float>(),
        var.item<float>(),
        C, N, D, H, W
    );
    return output;
}

// CUDA kernel for global average pooling
__global__ void global_avg_pool_kernel(
    const float* input, float* output, int N, int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    output[idx] = input[idx * C] / C;
}

torch::Tensor global_avg_pool_cuda(torch::Tensor input) {
    auto output = torch::empty({input.size(0)}, input.options());
    int N = input.size(0);
    int C = input.size(1);
    
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    
    global_avg_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C
    );
    return output;
}
"""

cpp_src = """
torch::Tensor scaled_batchnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor mean, torch::Tensor var);
torch::Tensor global_avg_pool_cuda(torch::Tensor input);
"""

# Load the CUDA extension
scaled_bn_gap = load_inline(
    name='scaled_bn_gap',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scaled_batchnorm_cuda', 'global_avg_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = scaled_bn_gap.scaled_batchnorm_cuda(x, self.batch_norm.weight, self.batch_norm.bias, 
                                               self.batch_norm.running_mean, self.batch_norm.running_var)
        x = scaled_bn_gap.global_avg_pool_cuda(x)
        return x