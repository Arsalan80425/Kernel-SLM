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

    int total_elements = blockDim.x * blockDim.y * blockDim.z;
    int idx = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);

    int c_out = c % out_channels;
    int c_in = c / out_channels;

    int h_in = (h_out - kernel_size + 2 * padding) / stride;
    int w_in = h_in;

    int input_offset = n * in_channels * height * width + c_in * height * width + h_in * width + w_in;
    float input_val = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int h_in_i = h_in + i;
        int w_in_i = w_in + i;
        if (h_in_i >= 0 && h_in_i < height && w_in_i >= 0 && w_in_i < width) {
            input_val += input[input_offset + h_in_i * width + w_in_i];
        }
    }

    float conv_weight_val = conv_weight[c_out * in_channels + c_in];
    float conv_bias_val = conv_bias[c_out];
    float bn_weight_val = bn_weight[c_out];
    float bn_bias_val = bn_bias[c_out];
    float bn_mean = bn_running_mean[c_out];
    float bn_var = bn_running_var[c_out];
    float groupnorm_weight_val = groupnorm_weight[c_out * num_groups + c_out / out_channels];
    float groupnorm_bias_val = groupnorm_bias[c_out * num_groups + c_out / out_channels];

    float normalized_val = (input_val * conv_weight_val + conv_bias_val) * bn_weight_val;
    normalized_val = (normalized_val - bn_mean) / sqrtf(bn_var + 1e-5);
    normalized_val = fmaxf(0.0f, normalized_val);
    normalized_val = normalized_val * groupnorm_weight_val + groupnorm_bias_val;
    normalized_val = fminf(fmaxf(normalized_val, -1.0f), 1.0f);

    output[n * out_channels * height * width + c_out * height * width + h_out * width] = normalized_val;
}

__global__ void fused_conv_transpose_batchnorm_tanh_maxpool_groupnorm_kernel_2d(
    const float* input, const float* conv_weight, const float* conv_bias,
    const float* bn_weight, const float* bn_bias, const float* bn_running_mean, const float* bn_running_var,
    const float* groupnorm_weight, const float* groupnorm_bias, float* output,
    int batch_size, int in_channels, int out_channels, int height, int width,
    int kernel_size, int stride, int padding, int groups, int num_groups
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h_out = blockIdx.z;

    int total_elements = blockDim.x * blockDim.y * blockDim.z;
    int idx = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);

    int c_out = c % out_channels;
    int c_in = c / out_channels;

    int h_in = (h_out - kernel_size + 2 * padding) / stride;
    int w_in = h_in;

    int input_offset = n * in_channels * height * width + c_in * height * width + h_in * width + w_in;
    float input_val = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int h_in_i = h_in + i;
        int w_in_i = w_in + i;
        if (h_in_i >= 0 && h_in_i < height && w_in_i >= 0 && w_in_i < width) {
            input_val += input[input_offset + h_in_i * width + w_in_i];
        }
    }

    float conv_weight_val = conv_weight[c_out * in_channels + c_in];
    float conv_bias_val = conv_bias[c_out];
    float bn_weight_val = bn_weight[c_out];
    float bn_bias_val = bn_bias[c_out];
    float bn_mean = bn_running_mean[c_out];
    float bn_var = bn_running_var[c_out];
    float groupnorm_weight_val = groupnorm_weight[c_out * num_groups + c_out / out_channels];
    float groupnorm_bias_val = groupnorm_bias[c_out * num_groups + c_out / out_channels];

    float normalized_val = (input_val * conv_weight_val + conv_bias_val) * bn_weight_val;
    normalized_val = (normalized_val - bn_mean) / sqrtf(bn_var + 1e-5);
    normalized_val = fmaxf(0.0f, normalized_val);
    normalized_val = normalized_val * groupnorm_weight_val + groupnorm_bias_val;
    normalized_val = fminf(fmaxf(normalized_val, -1.0f), 1.0f);

    output[n * out_channels * height * width + c_out * height * width + h_out * width] = normalized_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor conv_weight, torch::Tensor conv_bias,
    torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_running_mean, torch::Tensor bn_running_var,
    torch::Tensor groupnorm_weight, torch::Tensor groupnorm_bias
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = conv_weight.size(0);
    int height = input.size(2);
    int width = input.size(3);

    int kernel_size = 5;
    int stride = 1;
    int padding = 1;
    int groups = 8;
    int num_groups = 8;

    int total_blocks = batch_size * out_channels * (height / 2);
    int threads_per_block = 256;

    auto output = torch::empty({batch_size, out_channels, height / 2, width / 2}, input.options());

    fused_conv_transpose_batchnorm_tanh_maxpool_groupnorm_kernel<<<total_blocks, threads_per_block>>>(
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
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor conv_weight, torch::Tensor conv_bias,
                             torch::Tensor bn_weight, torch::Tensor bn_bias, torch::Tensor bn_running_mean,
                             torch::Tensor bn_running_var, torch::Tensor groupnorm_weight, torch::Tensor groupnorm_bias);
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
            self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.running_mean,
            self.batch_norm.running_var, self.group_norm.weight, self.group_norm.bias
        )