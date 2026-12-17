```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_scale_kernel(
    const float* input, float* output, const float* weight, const float* bias,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int weight_depth, int weight_height, int weight_width,
    float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_depth * output_height * output_width) return;

    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c_out = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    int c_in = c_out * weight_depth * weight_height * weight_width / weight_channels;
    int start_d = d * stride_depth - padding_depth;
    int start_h = h * stride_height - padding_height;
    int start_w = w * stride_width - padding_width;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_depth; ++kd) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kw = 0; kw < kernel_width; ++kw) {
                int in_d = start_d + kd;
                int in_h = start_h + kh;
                int in_w = start_w + kw;
                if (in_d >= 0 && in_d < input_depth && in_h >= 0 && in_h < input_height && in_w >= 0 && in_w < input_width) {
                    int input_idx = n * input_channels * input_depth * input_height * input_width +
                                    c_in * input_depth * input_height * input_width +
                                    in_d * input_height * input_width +
                                    in_h * input_width +
                                    in_w;
                    sum += input[input_idx];
                }
            }
        }
    }

    int weight_idx = c_out * weight_channels * weight_depth * weight_height * weight_width +
                     c_in * weight_depth * weight_height * weight_width +
                     kd * weight_height * weight_width +
                     kh * weight_width +
                     kw;
    float val = sum * weight[weight_idx] + bias[weight_idx];
    val *= scale;
    output[idx] = val;
}

__global__ void maxpool3d_kernel(
    const float* input, float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_depth, int kernel_height, int kernel_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * input_channels * output_depth * output_height * output_width) return;

    int n = idx / (input_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % input_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    int start_d = d * kernel_depth;
    int start_h = h * kernel_height;
    int start_w = w * kernel_width;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_depth; ++kd) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kw = 0; kw < kernel_width; ++kw) {
                int in_d = start_d + kd;
                int in_h = start_h + kh;
                int in_w = start_w + kw;
                if (in_d < input_depth && in_h < input_height && in_w < input_width) {
                    int input_idx = n * input_channels * input_depth * input_height * input_width +
                                    c * input_depth * input_height * input_width +
                                    in_d * input_height * input_width +
                                    in_h * input_width +
                                    in_w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    int output_idx = n * input_channels * output_depth * output_height * output_width +
                     c * output_depth * output_height * output_width +
                     d * output_height * output_width +
                     h * output_width +
                     w;
    output[output_idx] = max_val;
}

__global__ void avgpool_clamp_kernel(
    const float* input, float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * input_channels) return;

    int n = idx / input_channels;
    int c = idx % input_channels;

    float sum = 0.0f;
    for (int d = 0; d < input_depth; ++d) {
        for (int h = 0; h < input_height; ++h) {
            for (int w = 0; w < input_width; ++w) {
                int input_idx = n * input_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                d * input_height * input_width +
                                h * input_width +
                                w;
                sum += input[input_idx];
            }
        }
    }

    float avg = sum / (input_depth * input_height * input_width);
    output[idx] = fminf(fmaxf(avg, 0.0f), 1.0f);
}
"""

cpp_src = """
torch::Tensor conv_transpose_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding,
    float scale
);

torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size);

torch::Tensor avgpool_clamp_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'conv_transpose_scale_cuda',
        'maxpool3d_cuda',
        'avgpool_clamp_cuda'
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        # Get kernel sizes and strides for ConvTranspose3d
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_channels = self.conv_transpose.out_channels
        
        #