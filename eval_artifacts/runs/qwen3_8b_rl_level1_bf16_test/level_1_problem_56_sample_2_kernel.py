import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose + Pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_pooling_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int M, int C, int H, int W,
    int kernel_H, int kernel_W, int stride_H, int stride_W,
    int pad_H, int pad_W, int dilation_H, int dilation_W,
    int out_H, int out_W, int channels_out,
    float pool_kernel, float pool_stride
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= M * channels_out * out_H * out_W) return;

    int n = output_idx / (channels_out * out_H * out_W);
    int c_out = (output_idx / (out_H * out_W)) % channels_out;
    int h_out = (output_idx / out_W) % out_H;
    int w_out = output_idx % out_W;

    int kernel_start_h = h_out * stride_H - pad_H;
    int kernel_start_w = w_out * stride_W - pad_W;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_H; ++kh) {
        int input_h = kernel_start_h + kh * dilation_H;
        if (input_h < 0 || input_h >= H) continue;
        for (int kw = 0; kw < kernel_W; ++kw) {
            int input_w = kernel_start_w + kw * dilation_W;
            if (input_w < 0 || input_w >= W) continue;

            int c_in = c_out * C / channels_out;
            int input_idx = n * C * H * W + c_in * H * W + input_h * W + input_w;
            float val = input[input_idx];

            // Apply pooling
            int pool_start_h = input_h / pool_kernel;
            int pool_start_w = input_w / pool_kernel;
            int pool_idx = pool_start_h * pool_kernel * pool_start_w;
            sum += val * weight[pool_idx] * (c_in == c_out * C / channels_out ? 1.0f : 0.0f);
        }
    }

    sum += bias[c_out];
    output[output_idx] = sum;
}

torch::Tensor fused_conv_transpose_pooling_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_H, int kernel_W, int stride_H, int stride_W,
    int pad_H, int pad_W, int dilation_H, int dilation_W,
    int pool_kernel, int pool_stride
) {
    auto output = torch::empty({input.size(0), weight.size(0), input.size(2) * stride_H, input.size(3) * stride_W}, input.options());
    int M = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int channels_out = weight.size(0);
    int out_H = H * stride_H;
    int out_W = W * stride_W;

    int total_elements = M * channels_out * out_H * out_W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_pooling_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        M, C, H, W,
        kernel_H, kernel_W, stride_H, stride_W,
        pad_H, pad_W, dilation_H, dilation_W,
        out_H, out_W, channels_out,
        pool_kernel, pool_stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_pooling_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_H, int kernel_W, int stride_H, int stride_W,
    int pad_H, int pad_W, int dilation_H, int dilation_W,
    int pool_kernel, int pool_stride
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_pooling_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple, padding: tuple, dilation: tuple, groups: int, bias: bool):
        super().__init__()
        self.conv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            dilation=dilation, groups=groups, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_H, kernel_W = self.conv.kernel_size
        stride_H, stride_W = self.conv.stride
        pad_H, pad_W = self.conv.padding
        dilation_H, dilation_W = self.conv.dilation
        pool_kernel = self.conv.stride[0]  # Using stride as pooling kernel size
        pool_stride = self.conv.stride[0]  # Using same stride for pooling
        return fused_ops.fused_conv_transpose_pooling_cuda(
            x, self.conv.weight, self.conv.bias,
            kernel_H, kernel_W, stride_H, stride_W,
            pad_H, pad_W, dilation_H, dilation_W,
            pool_kernel, pool_stride
        )