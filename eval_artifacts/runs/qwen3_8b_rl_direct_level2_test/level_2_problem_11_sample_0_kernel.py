import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__global__ void fused_conv_transpose_batchnorm_tanh_maxpool_groupnorm_kernel(
    const float* input, const float* conv_weight, const float* conv_bias,
    const float* bn_weight, const float* bn_bias, const float* bn_running_mean, const float* bn_running_var,
    const float* groupnorm_weight, const float* groupnorm_bias, float* output,
    int batch_size, int in_channels, int out_channels, int height, int width,
    int kernel_size, int stride, int padding, int groups, int num_groups
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h_out = blockIdx.z;
    int w_out = threadIdx.x;

    if (n >= batch_size || c >= out_channels || h_out >= height || w_out >= width) return;

    int c_in = c * out_channels / in_channels;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_out * stride - kh + padding;
        if (h_in < 0 || h_in >= height) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_out * stride - kw + padding;
            if (w_in < 0 || w_in >= width) continue;
            int input_idx = n * in_channels * height * width + c_in * height * width + h_in * width + w_in;
            float val = input[input_idx];
            max_val = fmaxf(max_val, val);
        }
    }

    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_out * stride - kh + padding;
        if (h_in < 0 || h_in >= height) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_out * stride - kw + padding;
            if (w_in < 0 || w_in >= width) continue;
            int input_idx = n * in_channels * height * width + c_in * height * width + h_in * width + w_in;
            sum += input[input_idx];
        }
    }

    float mean = sum / (kernel_h * kernel_w);
    float var = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_out * stride - kh + padding;
        if (h_in < 0 || h_in >= height) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_out * stride - kw + padding;
            if (w_in < 0 || w_in >= width) continue;
            int input_idx = n * in_channels * height * width + c_in * height * width + h_in * width + w_in;
            var += (input[input_idx] - mean) * (input[input_idx] - mean);
        }
    }
    var /= (kernel_h * kernel_w);
    float inv_std = rsqrtf(var + 1e-5);

    float gamma = bn_weight[c];
    float beta = bn_bias[c];
    float running_mean = bn_running_mean[c];
    float running_var = bn_running_var[c];
    float eps = 1e-5;
    float normalized = (input[input_idx] - running_mean) * inv_std * gamma + beta;

    int group_size = out_channels / num_groups;
    int group_idx = c % num_groups;
    int group_start = group_idx * group_size;
    int group_end = group_start + group_size;

    float sum_group = 0.0f;
    for (int i = group_start; i < group_end; ++i) {
        sum_group += normalized;
    }

    float mean_group = sum_group / group_size;
    float var_group = 0.0f;
    for (int i = group_start; i < group_end; ++i) {
        var_group += (normalized - mean_group) * (normalized - mean_group);
    }
    var_group /= group_size;
    float inv_std_group = rsqrtf(var_group + 1e-5);

    float gamma_group = groupnorm_weight[group_idx];
    float beta_group = groupnorm_bias[group_idx];
    float normalized_group = (normalized - mean_group) * inv_std_group * gamma_group + beta_group;

    int output_idx = n * out_channels * height * width + c * height * width + h_out * width + w_out;
    output[output_idx] = normalized_group;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor conv_weight, torch::Tensor conv_bias,
    torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_running_mean, torch::Tensor bn_running_var,
    torch::Tensor groupnorm_weight, torch::Tensor groupnorm_bias, int kernel_size, int stride, int padding, int groups, int num_groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = conv_weight.size(0);

    int total_blocks = batch_size * out_channels * height;
    int threads_per_block = 256;
    int grid_size = (total_blocks + threads_per_block - 1) / threads_per_block;

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    fused_conv_transpose_batchnorm_tanh_maxpool_groupnorm_kernel<<<grid_size, threads_per_block>>>(
        input.data_ptr<float>(), conv_weight.data_ptr<float>(), conv_bias.data_ptr<float>(),
        bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(), bn_running_mean.data_ptr<float>(),
        bn_running_var.data_ptr<float>(), groupnorm_weight.data_ptr<float>(), groupnorm_bias.data_ptr<float>(),
        output.data_ptr<float>(), batch_size, in_channels, out_channels, height, width,
        kernel_size, stride, padding, groups, num_groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor conv_weight, torch::Tensor conv_bias,
    torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_running_mean, torch::Tensor bn_running_var,
    torch::Tensor groupnorm_weight, torch::Tensor groupnorm_bias, int kernel_size, int stride, int padding, int groups, int num_groups
);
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
        return fused_ops.fused_ops_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.running_mean, self.batch_norm.running_var,
            self.group_norm.weight, self.group_norm.bias, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0],
            self.conv_transpose.padding[0], self.conv_transpose.groups, self.group_norm.num_groups
        )