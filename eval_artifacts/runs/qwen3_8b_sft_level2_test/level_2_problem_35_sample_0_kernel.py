import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations: Conv2d, subtract, HardSwish, MaxPool, Mish
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float subtract_value,
    float* output,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w,
    int channels,
    int stride_h_pool,
    int stride_w_pool
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total = output_h * output_w * channels;
    if (index >= total) return;

    int n = index / (output_h * output_w);
    int remaining = index % (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < input_h && w_in >= 0 && w_in < input_w) {
                int input_idx = n * channels * input_h * input_w + 
                               (kh + n * kernel_h) * channels * input_h * input_w + 
                               (kw + n * kernel_w) * channels * input_h * input_w +
                               h_in * input_w + w_in;
                sum += input[input_idx] * weight[kh * kernel_w + kw];
            }
        }
    }

    sum += bias[0];
    sum -= subtract_value;

    float hardswish = sum * fmaxf(0.0f, fminf(1.0f, sum / 6.0f + 0.5f));

    int h_out_pool = h_out / stride_h_pool;
    int w_out_pool = w_out / stride_w_pool;

    output[index] = hardswish;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int stride_h_pool,
    int stride_w_pool
) {
    int input_h = input.size(2);
    int input_w = input.size(3);
    int channels = input.size(1);
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;
    auto output = torch::empty({input.size(0), channels, output_h, output_w}, input.options());

    int num_blocks = (output_h * output_w * channels + 255) / 256;
    fused_ops_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        subtract_value,
        output.data_ptr<float>(),
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_h,
        output_w,
        channels,
        stride_h_pool,
        stride_w_pool
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float subtract_value,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int stride_h_pool,
    int stride_w_pool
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
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        kernel_h = self.conv.kernel_size[0]
        kernel_w = self.conv.kernel_size[1]
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        padding_h = self.conv.padding[0]
        padding_w = self.conv.padding[1]
        stride_h_pool = self.pool.stride[0]
        stride_w_pool = self.pool.stride[1]

        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.subtract_value,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            stride_h_pool,
            stride_w_pool
        )