import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_scale_kernel(float* input, float scale, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = input[idx] * scale;
    }
}

__global__ void fused_scale_batch_norm_kernel(float* input, float* weight, float* bias, 
                                             float* running_mean, float* running_var, 
                                             float eps, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float inv_std = 1.0f / sqrtf(running_var[idx] + eps);
        output[idx] = (input[idx] - running_mean[idx]) * inv_std * weight[idx] + bias[idx];
    }
}

__global__ void fused_global_avg_pool3d_kernel(float* input, float* output, int N, int C, 
                                               int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C) {
        int n = idx / C;
        int c = idx % C;
        float sum = 0.0f;
        for (int d = 0; d < D; ++d) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
                    sum += input[input_idx];
                }
            }
        }
        output[idx] = sum / (D * H * W);
    }
}

torch::Tensor fused_scale_cuda(torch::Tensor input, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_scale_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), scale, output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor fused_scale_batch_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                          torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_scale_batch_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(), eps,
        output.data_ptr<float>(), num_elements
    );
    return output;
}

torch::Tensor fused_global_avg_pool3d_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    auto output = torch::empty({N, C}, input.options());
    const int block_size = 256;
    int grid_size = (N * C + block_size - 1) / block_size;
    fused_global_avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_scale_cuda(torch::Tensor input, float scale);
torch::Tensor fused_scale_batch_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                          torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor fused_global_avg_pool3d_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_scale_cuda', 'fused_scale_batch_norm_cuda', 'fused_global_avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = fused_ops.fused_scale_cuda(x, self.scale_factor)
        x = fused_ops.fused_scale_batch_norm_cuda(
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var, self.batch_norm.eps
        )
        x = fused_ops.fused_global_avg_pool3d_cuda(x)
        return x