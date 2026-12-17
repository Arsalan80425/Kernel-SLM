import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Fused CUDA kernels for ConvTranspose + BatchNorm + Tanh + MaxPool + GroupNorm
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input, const float* weight, const float* bias,
    const float* bn_weight, const float* bn_bias, const float* running_mean,
    const float* running_var, float eps, float* output,
    int B, int C, int H, int W, int kernel_size, int stride, int padding,
    int num_groups, int group_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * num_groups * H * W) return;

    int b = idx / (num_groups * H * W);
    int g = (idx / H / W) % num_groups;
    int h = (idx / W) % H;
    int w = idx % W;

    int input_h = h * stride - padding;
    int input_w = w * stride - padding;
    float max_val = -INFINITY;

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_hi = input_h + i;
            int input_wi = input_w + j;
            if (input_hi >= 0 && input_wi >= 0 && input_hi < H && input_wi < W) {
                int c = g * group_size + ((input_hi + input_wi) / 2) % group_size;
                int input_idx = b * C * H * W + c * H * W + input_hi * W + input_wi;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float mean = running_mean[g * num_groups + g];
    float var = running_var[g * num_groups + g];
    float inv_std = rsqrtf(var + eps);

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_hi = input_h + i;
            int input_wi = input_w + j;
            if (input_hi >= 0 && input_wi >= 0 && input_hi < H && input_wi < W) {
                int c = g * group_size + ((input_hi + input_wi) / 2) % group_size;
                int input_idx = b * C * H * W + c * H * W + input_hi * W + input_wi;
                sum += input[input_idx];
            }
        }
    }
    float avg = sum / (kernel_size * kernel_size);

    float sum_sq = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_hi = input_h + i;
            int input_wi = input_w + j;
            if (input_hi >= 0 && input_wi >= 0 && input_hi < H && input_wi < W) {
                int c = g * group_size + ((input_hi + input_wi) / 2) % group_size;
                int input_idx = b * C * H * W + c * H * W + input_hi * W + input_wi;
                sum_sq += (input[input_idx] - avg) * (input[input_idx] - avg);
            }
        }
    }
    float var = sum_sq / (kernel_size * kernel_size);
    float inv_std = rsqrtf(var + eps);

    float normalized = (max_val - mean) * inv_std;
    float scaled = normalized * bn_weight[g * num_groups + g] + bn_bias[g * num_groups + g];
    output[idx] = scaled;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor running_mean,
    torch::Tensor running_var, float eps, int kernel_size, int stride, int padding,
    int num_groups, int group_size) {

    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_elements = B * num_groups * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        bn_weight.const_data_ptr<float>(),
        bn_bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        output.mutable_data_ptr<float>(),
        B, C, H, W,
        kernel_size, stride, padding,
        num_groups, group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor running_mean,
    torch::Tensor running_var, float eps, int kernel_size, int stride, int padding,
    int num_groups, int group_size);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        num_groups = self.group_norm.num_groups
        group_size = self.group_norm.num_channels // num_groups
        
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps,
            kernel_size,
            stride,
            padding,
            num_groups,
            group_size
        )