import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d, BatchNorm3d, and AvgPool3d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_batchnorm_avgpool3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* batchnorm_weight,
    const float* batchnorm_bias,
    float eps,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_batch, int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    float* output
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = output_batch * output_channels * output_depth * output_height * output_width;
    if (output_idx >= total_output_elements) return;

    // Compute output indices
    int batch = output_idx / (output_channels * output_depth * output_height * output_width);
    int remainder = output_idx % (output_channels * output_depth * output_height * output_width);
    int channels = remainder / (output_depth * output_height * output_width);
    remainder = remainder % (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder = remainder % (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    // Calculate input spatial window
    int input_d_start = d * stride_d - pad_d;
    int input_h_start = h * stride_h - pad_h;
    int input_w_start = w * stride_w - pad_w;

    // Check window boundaries
    int valid_d_start = std::max(input_d_start, 0);
    int valid_d_end = std::min(input_d_start + kernel_d, input_depth);
    int valid_h_start = std::max(input_h_start, 0);
    int valid_h_end = std::min(input_h_start + kernel_h, input_height);
    int valid_w_start = std::max(input_w_start, 0);
    int valid_w_end = std::min(input_w_start + kernel_w, input_width);

    // Calculate valid input elements
    int valid_elements = (valid_d_end - valid_d_start) * (valid_h_end - valid_h_start) * (valid_w_end - valid_w_start);
    if (valid_elements == 0) return;

    // Compute sum of input elements
    float input_sum = 0.0f;
    for (int id = valid_d_start; id < valid_d_end; ++id) {
        for (int ih = valid_h_start; ih < valid_h_end; ++ih) {
            for (int iw = valid_w_start; iw < valid_w_end; ++iw) {
                int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                channels * input_depth * input_height * input_width +
                                id * input_height * input_width +
                                ih * input_width +
                                iw;
                input_sum += input[input_idx];
            }
        }
    }

    // Compute average and apply batchnorm
    float avg = input_sum / valid_elements;
    float normalized = (avg - running_mean[channels]) / sqrtf(running_var[channels] + eps);
    normalized = normalized * batchnorm_weight[channels] + batchnorm_bias[channels];

    // Apply second average pooling
    int pooled_h = h / 2;
    int pooled_w = w / 2;
    int pooled_idx = batch * output_channels * output_depth * output_height * output_width +
                     channels * output_depth * output_height * output_width +
                     d * output_height * output_width +
                     pooled_h * output_width +
                     pooled_w;
    output[pooled_idx] = normalized;
}

torch::Tensor conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor batchnorm_weight,
    torch::Tensor batchnorm_bias,
    float eps
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_batch = input_batch;
    int output_channels = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);
    int stride_d = input.stride(2);
    int stride_h = input.stride(3);
    int stride_w = input.stride(4);
    int pad_d = kernel_d / 2;
    int pad_h = kernel_h / 2;
    int pad_w = kernel_w / 2;

    int output_depth = (input_depth + 2 * pad_d - kernel_d) / stride_d + 1;
    int output_height = (input_height + 2 * pad_h - kernel_h) / stride_h + 1;
    int output_width = (input_width + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({output_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_batchnorm_avgpool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        batchnorm_weight.const_data_ptr<float>(),
        batchnorm_bias.const_data_ptr<float>(),
        eps,
        input_batch, input_channels, input_depth, input_height, input_width,
        output_batch, output_channels, output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        output.mutable_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_avgpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor batchnorm_weight,
    torch::Tensor batchnorm_bias,
    float eps
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_avgpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.avg_pool1 = nn.AvgPool3d(kernel_size=2)
        self.avg_pool2 = nn.AvgPool3d(kernel_size=2)

    def forward(self, x):
        return fused_ops.conv_transpose_batchnorm_avgpool3d_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.eps
        )