import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_bn_tanh_max_pool_group_norm_kernel(
    const float* input, float* output,
    const float* bn_weight, const float* bn_bias,
    const float* group_norm_weight, const float* group_norm_bias,
    int B, int G, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int group_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * G * H * W;
    if (idx >= total_elements) return;

    // Calculate batch, group, spatial position
    int b = idx / (G * H * W);
    int rem = idx % (G * H * W);
    int g = rem / (H * W);
    rem = rem % (H * W);
    int h = rem / W;
    int w = rem % W;

    // Get input channel start and group start
    int in_c_start = g * group_size;
    int out_c_start = g * group_size;

    // ConvTranspose + BatchNorm + Tanh
    float sum = 0.0f;
    for (int i = -padding; i <= kernel_size - padding; ++i) {
        for (int j = -padding; j <= kernel_size - padding; ++j) {
            int in_h = h + i;
            int in_w = w + j;
            if (in_h >= 0 && in_h < H && in_w >= 0 && in_w < W) {
                for (int c = in_c_start; c < in_c_start + group_size; ++c) {
                    sum += input[b * C * H * W + c * H * W + in_h * W + in_w];
                }
            }
        }
    }

    // ConvTranspose output calculation
    float conv_out = sum / (kernel_size * kernel_size);
    float bn_out = (conv_out - bn_bias[g]) / (bn_weight[g] * sqrtf(1.0f));
    float tanh_out = tanhf(bn_out);

    // Max pooling
    float max_val = -INFINITY;
    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int h_start = h * stride_h;
            int w_start = w * stride_w;
            int h_end = h_start + kernel_h;
            int w_end = w_start + kernel_w;
            for (int c = out_c_start; c < out_c_start + group_size; ++c) {
                for (int h_p = h_start; h_p < h_end; ++h_p) {
                    for (int w_p = w_start; w_p < w_end; ++w_p) {
                        int idx = b * C * H * W + c * H * W + h_p * W + w_p;
                        max_val = fmaxf(max_val, tanh_out);
                    }
                }
            }
        }
    }

    // GroupNorm
    float mean = 0.0f, var = 0.0f;
    for (int c = out_c_start; c < out_c_start + group_size; ++c) {
        int idx = b * C * H * W + c * H * W + h * W + w;
        mean += max_val;
        var += max_val * max_val;
    }
    mean /= group_size;
    var = (var / group_size) - (mean * mean);

    for (int c = out_c_start; c < out_c_start + group_size; ++c) {
        int idx = b * C * H * W + c * H * W + h * W + w;
        float normalized = (max_val - mean) / sqrtf(var + 1e-5f);
        output[idx] = normalized * group_norm_weight[g] + group_norm_bias[g];
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor bn_weight, torch::Tensor bn_bias,
    torch::Tensor group_norm_weight, torch::Tensor group_norm_bias,
    int kernel_size, int stride, int padding,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int group_size) {

    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int out_C = C;
    int out_H = H * stride + 2 * padding - kernel_size + 1;
    int out_W = W * stride + 2 * padding - kernel_size + 1;

    auto output = torch::empty({B, out_C, out_H, out_W}, input.options());

    int total_elements = B * group_size * out_H * out_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_bn_tanh_max_pool_group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        group_norm_weight.data_ptr<float>(),
        group_norm_bias.data_ptr<float>(),
        B, group_size, C, H, W,
        kernel_size, stride, padding,
        kernel_h, kernel_w, stride_h, stride_w,
        group_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor bn_weight, torch::Tensor bn_bias,
    torch::Tensor group_norm_weight, torch::Tensor group_norm_bias,
    int kernel_size, int stride, int padding,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int group_size);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        kernel_h = self.max_pool.kernel_size[0]
        kernel_w = self.max_pool.kernel_size[1]
        stride_h = self.max_pool.stride[0]
        stride_w = self.max_pool.stride[1]
        group_size = self.group_norm.num_channels // self.group_norm.num_groups

        return fused_ops.fused_ops_cuda(
            x, self.batch_norm.weight, self.batch_norm.bias,
            self.group_norm.weight, self.group_norm.bias,
            kernel_size, stride, padding,
            kernel_h, kernel_w, stride_h, stride_w,
            group_size
        )