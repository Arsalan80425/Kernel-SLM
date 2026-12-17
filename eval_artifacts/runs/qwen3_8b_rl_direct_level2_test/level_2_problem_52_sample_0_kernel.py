import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused activation and batch norm CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_activation_bn_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    // Calculate the sum of the convolved window
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_start = h - kernel_size / 2 + i;
        if (h_start < 0 || h_start >= H) continue;
        for (int j = 0; j < kernel_size; ++j) {
            int w_start = w - kernel_size / 2 + j;
            if (w_start < 0 || w_start >= W) continue;
            int input_idx = n * C * H * W + c * H * W + h_start * W + w_start;
            sum += input[input_idx];
        }
    }

    // Apply activation and batch norm
    float inv_std = 1.0f / sqrtf(sum + eps);
    float val = (sum * inv_std) * weight[c] + bias[c];
    output[idx] = val;
}

torch::Tensor fused_activation_bn_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_activation_bn_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        N, C, H, W,
        3, 1, 1
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_bn_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        return fused_ops.fused_activation_bn_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )