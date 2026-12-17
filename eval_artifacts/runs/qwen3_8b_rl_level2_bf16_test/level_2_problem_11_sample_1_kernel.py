import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_batchnorm_tanh_kernel(
    const float* input, const float* weight, const float* bias,
    const float* gamma, const float* beta, const float* running_mean,
    const float* running_var, float* output,
    int input_batch, int input_channels, int input_height, int input_width,
    int kernel_size, int stride, int padding,
    int output_channels, int output_height, int output_width,
    float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_height * output_width) return;

    int b = idx / (output_channels * output_height * output_width);
    int rem = idx % (output_channels * output_height * output_width);
    int c = rem / (output_height * output_width);
    rem = rem % (output_height * output_width);
    int h = rem / output_width;
    int w = rem % output_width;

    float sum = 0.0f;
    for (int i = -padding; i <= kernel_size - padding; ++i) {
        int in_h = h - i;
        for (int j = -padding; j <= kernel_size - padding; ++j) {
            int in_w = w - j;
            if (in_h >= 0 && in_h < input_height && in_w >= 0 && in_w < input_width) {
                int input_idx = b * input_channels * input_height * input_width +
                                c * input_height * input_width +
                                in_h * input_width + in_w;
                float val = input[input_idx];
                val = val * weight[c * output_channels + k];
                sum += val;
            }
        }
    }

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);
    float normalized = (sum - mean) * inv_std;
    float output_val = normalized * gamma[c] + beta[c];
    output_val = tanhf(output_val);
    output[idx] = output_val;
}

__global__ void maxpool_groupnorm_kernel(
    const float* input, float* output,
    int batch_size, int channels, int height, int width,
    int kernel_size, int stride, int groups,
    int C_per_group, int H_out, int W_out, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * groups * H_out * W_out) return;

    int b = idx / (groups * H_out * W_out);
    int g = (idx / (H_out * W_out)) % groups;
    int h = (idx / W_out) % H_out;
    int w = idx % W_out;

    int start_h = h * stride;
    int end_h = min(start_h + kernel_size, height);
    float max_val = -INFINITY;
    for (int i = start_h; i < end_h; ++i) {
        int input_idx = b * channels * height * width +
                        g * C_per_group * height * width +
                        (i * width + w) * C_per_group;
        max_val = fmaxf(max_val, max_val);
    }

    float mean = 0.0f, inv_std = 0.0f;
    for (int i = start_h; i < end_h; ++i) {
        int input_idx = b * channels * height * width +
                        g * C_per_group * height * width +
                        (i * width + w) * C_per_group;
        float val = input[input_idx];
        mean += val;
    }
    mean /= kernel_size;
    float sum_sq = 0.0f;
    for (int i = start_h; i < end_h; ++i) {
        int input_idx = b * channels * height * width +
                        g * C_per_group * height * width +
                        (i * width + w) * C_per_group;
        float val = input[input_idx] - mean;
        sum_sq += val * val;
    }
    float var = sum_sq / kernel_size;
    inv_std = rsqrtf(var + eps);

    for (int i = start_h; i < end_h; ++i) {
        int input_idx = b * channels * height * width +
                        g * C_per_group * height * width +
                        (i * width + w) * C_per_group;
        float val = input[input_idx] - mean;
        val = val * inv_std;
        output[input_idx] = val;
    }
}

torch::Tensor fused_conv_transpose_batchnorm_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var,
    int kernel_size, int stride, int padding, float eps) {
    auto output = torch::empty_like(input);
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_channels = weight.size(0);
    int output_height = input_height * stride + 2 * padding - kernel_size + 1;
    int output_width = input_width * stride + 2 * padding - kernel_size + 1;

    int total_elements = input_batch * output_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_batchnorm_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(), running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(), output.data_ptr<float>(),
        input_batch, input_channels, input_height, input_width,
        kernel_size, stride, padding,
        output_channels, output_height, output_width, eps
    );

    return output;
}

torch::Tensor maxpool_groupnorm_cuda(
    torch::Tensor input, int kernel_size, int stride, int groups, float eps) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int C_per_group = channels / groups;
    int H_out = (height - kernel_size) / stride + 1;
    int W_out = (width - kernel_size) / stride + 1;

    int total_elements = batch_size * groups * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool_groupnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, channels, height, width,
        kernel_size, stride, groups,
        C_per_group, H_out, W_out, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_batchnorm_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var,
    int kernel_size, int stride, int padding, float eps);

torch::Tensor maxpool_groupnorm_cuda(torch::Tensor input, int kernel_size, int stride, int groups, float eps);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_batchnorm_tanh_cuda', 'maxpool_groupnorm_cuda'],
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
        x = custom_ops.fused_conv_transpose_batchnorm_tanh_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0],
            self.batch_norm.eps
        )
        x = custom_ops.maxpool_groupnorm_cuda(x, self.max_pool.kernel_size[0], self.max_pool.stride[0], self.group_norm.num_groups, self.group_norm.eps)
        return x