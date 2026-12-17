import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + ReLU + HardSwish
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int C_out,
    int H_out,
    int W_out,
    int weight_h,
    int weight_w,
    int stride_weight_h,
    int stride_weight_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;

    for (int i = 0; i < kernel_h; ++i) {
        int h_in_start = h_out * stride_h - padding_h + i;
        if (h_in_start < 0 || h_in_start >= H_in) continue;

        for (int j = 0; j < kernel_w; ++j) {
            int w_in_start = w_out * stride_w - padding_w + j;
            if (w_in_start < 0 || w_in_start >= W_in) continue;

            int c_in = c_out * weight_h + i * weight_w;
            int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in_start * W_in + w_in_start;
            sum += input[input_idx] * weight[c_in * weight_h * weight_w + i * weight_w + j];
        }
    }

    sum += bias[c_out];
    float relu = fmaxf(sum, 0.0f);
    float hardswish = relu * fminf(fmaxf((relu + 3.0f) / 6.0f, 0.0f), 1.0f);
    output[idx] = hardswish;
}

torch::Tensor fused_conv_relu_hardswish_cuda(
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
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int weight_h = weight.size(2);
    int weight_w = weight.size(3);

    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_relu_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        C_out, H_out, W_out,
        weight_h, weight_w,
        stride_weight_h, stride_weight_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_relu_hardswish_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1]
        )