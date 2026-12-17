import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + BatchNorm + Mean Subtraction
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose_batchnorm_mean_sub_kernel(
    const float* input, float* output,
    const float* conv_weight, const float* conv_bias,
    const float* bn_weight, const float* bn_bias, const float* bn_running_mean, const float* bn_running_var,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    float eps
) {
    int batch = blockIdx.x;
    int input_c = blockIdx.y;
    int output_d = blockIdx.z;

    int input_d_start = output_d * stride_d - (kernel_d / 2);
    int input_h_start = (output_h / 2) * stride_h - (kernel_h / 2);
    int input_w_start = (output_w / 2) * stride_w - (kernel_w / 2);

    float sum = 0.0f;
    for (int input_d = input_d_start; input_d < input_d_start + kernel_d; input_d++) {
        for (int input_h = input_h_start; input_h < input_h_start + kernel_h; input_h++) {
            for (int input_w = input_w_start; input_w < input_w_start + kernel_w; input_w++) {
                if (input_d >= 0 && input_d < input_depth && input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                    int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                    input_c * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;
                    float val = input[input_idx];
                    sum += val;
                }
            }
        }
    }

    float mean = sum / (kernel_d * kernel_h * kernel_w);
    float inv_std = rsqrtf(1.0f / (kernel_d * kernel_h * kernel_w) * sum * sum / (kernel_d * kernel_h * kernel_w) + eps);

    for (int input_d = input_d_start; input_d < input_d_start + kernel_d; input_d++) {
        for (int input_h = input_h_start; input_h < input_h_start + kernel_h; input_h++) {
            for (int input_w = input_w_start; input_w < input_w_start + kernel_w; input_w++) {
                if (input_d >= 0 && input_d < input_depth && input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                    int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                    input_c * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;
                    float val = input[input_idx];
                    val = (val - mean) * inv_std * bn_weight[input_c] + bn_bias[input_c];
                    val -= mean;
                    output[input_idx] = val;
                }
            }
        }
    }
}

torch::Tensor conv_transpose_batchnorm_mean_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    float eps
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + kernel_d - 1) / stride_d;
    int output_height = (input_height + kernel_h - 1) / stride_h;
    int output_width = (input_width + kernel_w - 1) / stride_w;

    torch::Tensor output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    int block_size = 256;
    int grid_size = input_batch * input_channels * output_depth;

    conv_transpose_batchnorm_mean_sub_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        bn_running_mean.data_ptr<float>(),
        bn_running_var.data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_mean_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor bn_running_mean,
    torch::Tensor bn_running_var,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    float eps
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        kernel_d = self.conv_transpose.kernel_size[0]
        kernel_h = self.conv_transpose.kernel_size[1]
        kernel_w = self.conv_transpose.kernel_size[2]
        stride_d = self.conv_transpose.stride[0]
        stride_h = self.conv_transpose.stride[1]
        stride_w = self.conv_transpose.stride[2]
        eps = self.batch_norm.eps

        return conv_ext.conv_transpose_batchnorm_mean_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            kernel_d,
            kernel_h,
            kernel_w,
            stride_d,
            stride_h,
            stride_w,
            eps
        )