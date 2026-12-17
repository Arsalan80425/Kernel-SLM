import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int output_h,
    int output_w,
    int input_stride_n,
    int input_stride_c,
    int input_stride_h,
    int input_stride_w,
    int output_stride_n,
    int output_stride_c,
    int output_stride_h,
    int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_h * output_w) return;

    int n = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    float min_val = INFINITY;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_out * stride_h - kh;
        if (h_in < 0 || h_in >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_out * stride_w - kw;
            if (w_in < 0 || w_in >= input_w) continue;

            int input_idx = n * input_stride_n + c * input_stride_c + h_in * input_stride_h + w_in * input_stride_w;
            float val = input[input_idx];
            min_val = fminf(val, min_val);
        }
    }

    float sum_val = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_out * stride_h - kh;
        if (h_in < 0 || h_in >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_out * stride_w - kw;
            if (w_in < 0 || w_in >= input_w) continue;

            int input_idx = n * input_stride_n + c * input_stride_c + h_in * input_stride_h + w_in * input_stride_w;
            sum_val += input[input_idx];
        }
    }

    float gelu = 0.5f * sum_val * (1.0f + tanhf(0.7978845608f * (sum_val + 0.044715f * sum_val * sum_val * sum_val)));
    int output_idx = n * output_stride_n + c * output_stride_c + h_out * output_stride_h + w_out * output_stride_w;
    output[output_idx] = gelu + bias[c];
}

torch::Tensor fused_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    int out_channels = weight.size(0);
    int output_h = (input_h + 2 * padding - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);
    
    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    const int block_size = 256;
    int num_blocks = (batch_size * out_channels * output_h * output_w + block_size - 1) / block_size;
    
    fused_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        output_h,
        output_w,
        input_stride_n,
        input_stride_c,
        input_stride_h,
        input_stride_w,
        output_stride_n,
        output_stride_c,
        output_stride_h,
        output_stride_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        return fused_ops.fused_cuda(x, self.conv_transpose.weight, self.bias, kernel_h, kernel_w, stride_h, stride_w)