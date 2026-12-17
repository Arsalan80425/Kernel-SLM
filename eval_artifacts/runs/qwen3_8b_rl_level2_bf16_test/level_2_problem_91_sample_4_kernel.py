import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Softmax + AddBias + Scale + Sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_transpose_softmax_add_scale_sigmoid_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int input_batch,
    int input_channels,
    int input_height,
    int input_width,
    int output_channels,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int weight_stride_c,
    int weight_stride_h,
    int weight_stride_w,
    int bias_stride_c
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_height * output_width) return;

    // Calculate output dimensions
    int b = idx / (output_channels * output_height * output_width);
    int c = (idx / (output_height * output_width)) % output_channels;
    int h_out = (idx / output_width) % output_height;
    int w_out = idx % output_width;

    // Calculate input dimensions
    int h_in = (h_out * stride - output_padding - padding) / kernel_size;
    int w_in = (w_out * stride - output_padding - padding) / kernel_size;

    // Compute spatial convolution sum
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in_start = h_in * kernel_size + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in_start = w_in * kernel_size + kw;
            if (h_in_start >= 0 && h_in_start < input_height && w_in_start >= 0 && w_in_start < input_width) {
                int input_idx = b * input_channels * input_height * input_width +
                                c * input_height * input_width +
                                h_in_start * input_width +
                                w_in_start;
                sum += input[input_idx];
            }
        }
    }

    // Compute softmax
    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in_start = h_in * kernel_size + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in_start = w_in * kernel_size + kw;
            if (h_in_start >= 0 && h_in_start < input_height && w_in_start >= 0 && w_in_start < input_width) {
                int input_idx = b * input_channels * input_height * input_width +
                                c * input_height * input_width +
                                h_in_start * input_width +
                                w_in_start;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    float sum_exp = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in_start = h_in * kernel_size + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in_start = w_in * kernel_size + kw;
            if (h_in_start >= 0 && h_in_start < input_height && w_in_start >= 0 && w_in_start < input_width) {
                int input_idx = b * input_channels * input_height * input_width +
                                c * input_height * input_width +
                                h_in_start * input_width +
                                w_in_start;
                float val = input[input_idx] - max_val;
                sum_exp += expf(val);
            }
        }
    }

    float softmax_val = sum_exp > 0 ? logf(sum_exp) : 0.0f;

    // Apply bias, scale, and sigmoid
    float val = (softmax_val + bias[c]) * scaling_factor;
    output[idx] = 1.0f / (1.0f + expf(-val));
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    // Calculate output dimensions
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    
    int output_height = (input_height + 2*padding - output_padding) / stride + 1;
    int output_width = (input_width + 2*padding - output_padding) / stride + 1;
    int output_channels = weight.size(0);
    
    auto output = torch::empty({input_batch, output_channels, output_height, output_width}, input.options());
    
    // Get weight strides
    int weight_stride_c = weight.stride(1);
    int weight_stride_h = weight.stride(2);
    int weight_stride_w = weight.stride(3);
    
    // Launch kernel
    int num_elements = input_batch * output_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_conv_transpose_softmax_add_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_height,
        input_width,
        output_channels,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        output_padding,
        weight_stride_c,
        weight_stride_h,
        weight_stride_w,
        bias.stride(0)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor, 
                             int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )