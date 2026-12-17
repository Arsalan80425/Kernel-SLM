import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv + Tanh + Scale + Bias
source = """
#include <torch/extension.h>

__global__ void fused_conv_tanh_scale_bias_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_h * output_w * output_channels) return;

    int n = idx / (output_h * output_w);
    int remaining = idx % (output_h * output_w);
    int oh = remaining / output_w;
    int ow = remaining % output_w;

    float sum = 0.0f;
    for (int ic = 0; ic < input_channels; ++ic) {
        int ih_start = oh * stride_h - padding_h;
        int iw_start = ow * stride_w - padding_w;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = ih_start + kh;
            if (ih < 0 || ih >= input_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = iw_start + kw;
                if (iw < 0 || iw >= input_w) continue;
                int input_idx = n * input_channels * input_h * input_w +
                                ic * input_h * input_w +
                                ih * input_w +
                                iw;
                int weight_idx = ic * output_channels * kernel_h * kernel_w +
                                 output_channels * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    float val = sum * bias[output_channels];
    output[idx] = tanhf(val);
}

__global__ void fused_max_pool_kernel(const float* input, float* output, int input_h, int input_w, int kernel_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_h * output_w * output_channels) return;

    int n = idx / (output_h * output_w);
    int remaining = idx % (output_h * output_w);
    int oh = remaining / output_w;
    int ow = remaining % output_w;

    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int ih = oh * stride + kh;
        if (ih >= input_h) break;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int iw = ow * stride + kw;
            if (iw >= input_w) break;
            int input_idx = n * input_h * input_w + ih * input_w + iw;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }
    output[idx] = max_val;
}

torch::Tensor fused_conv_tanh_scale_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), output_channels, output_h, output_w}, input.options());
    int total_elements = output_h * output_w * output_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_tanh_scale_bias_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        input_h,
        input_w,
        output_h,
        output_w
    );

    return output;
}

torch::Tensor fused_max_pool_cuda(torch::Tensor input, int kernel_size, int stride) {
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h - kernel_size) / stride + 1;
    int output_w = (input_w - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), input.size(1), output_h, output_w}, input.options());
    int total_elements = output_h * output_w * input.size(1);
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_max_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_h,
        input_w,
        kernel_size,
        stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_tanh_scale_bias_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w);
torch::Tensor fused_max_pool_cuda(torch::Tensor input, int kernel_size, int stride);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_tanh_scale_bias_cuda', 'fused_max_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        padding_h, padding_w = self.conv.padding
        x = fused_ops.fused_conv_tanh_scale_bias_cuda(x, self.conv.weight, self.bias, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w)
        x = fused_ops.fused_max_pool_cuda(x, self.max_pool.kernel_size[0], self.max_pool.stride[0])
        return x