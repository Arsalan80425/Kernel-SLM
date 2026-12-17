import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Sub + Tanh
source = """
#include <torch/extension.h>

__global__ void conv_transpose_sub_tanh_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    int batch_size, int in_channels, int out_channels,
    int input_h, int input_w,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_h * output_w) return;

    int b = idx / (out_channels * output_h * output_w);
    int rem = idx % (out_channels * output_h * output_w);
    int c = rem / (output_h * output_w);
    rem %= (output_h * output_w);
    int oh = rem / output_w;
    int ow = rem % output_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int ih = oh * stride_h - kh - padding_h;
        if (ih < 0 || ih >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int iw = ow * stride_w - kw - padding_w;
            if (iw < 0 || iw >= input_w) continue;
            int input_idx = b * in_channels * input_h * input_w + c * input_h * input_w + ih * input_w + iw;
            sum += input[input_idx] * weight[c * kernel_h * kernel_w + kh * kernel_w + kw];
        }
    }
    sum -= bias[c];
    output[idx] = tanhf(sum);
}

torch::Tensor conv_transpose_sub_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int out_channels = weight.size(0);
    int output_h = (input_h + 2 * padding_h - output_padding_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_sub_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_h, input_w,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_sub_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_sub_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_ext.conv_transpose_sub_tanh_cuda(
            x, self.conv_transpose.weight, self.bias,
            self.conv_transpose.stride[0], self.conv_transpose.stride[1],
            self.conv_transpose.padding[0], self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0], self.conv_transpose.output_padding[1]
        )