import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for Conv2d, fused activation, and GroupNorm
source = """
#include <torch/extension.h>

__global__ void fused_add_mul_sigmoid_kernel(const float* input, const float* bias, const float* scale, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(0.0f, fminf(1.0f, (input[idx] + bias[0]) * scale[0]));
    }
}

torch::Tensor fused_add_mul_sigmoid_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_add_mul_sigmoid_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, int N, int C, int H, int W, int G) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * G * H * W) return;

    int n = idx / (G * H * W);
    int g = (idx / (H * W)) % G;
    int h = (idx / W) % H;
    int w = idx % W;

    int c_start = g * C / G;
    int c_end = (g + 1) * C / G;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int c = c_start; c < c_end; ++c) {
        float val = input[((n * C + c) * H + h) * W + w];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / (c_end - c_start);
    float var = (sum_sq / (c_end - c_start)) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    for (int c = c_start; c < c_end; ++c) {
        float val = input[((n * C + c) * H + h) * W + w];
        float normalized = (val - mean) * inv_std;
        output[((n * C + c) * H + h) * W + w] = normalized * gamma[c] + beta[c];
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, int num_groups) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);

    int num_elements = N * G * H * W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    group_norm_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(), eps, N, C, H, W, num_groups);

    return output;
}
"""

cpp_src = """
torch::Tensor fused_add_mul_sigmoid_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, int num_groups);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_add_mul_sigmoid_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = custom_ops.fused_add_mul_sigmoid_cuda(x, self.bias, self.scale)
        return custom_ops.group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.eps, self.group_norm.num_groups)