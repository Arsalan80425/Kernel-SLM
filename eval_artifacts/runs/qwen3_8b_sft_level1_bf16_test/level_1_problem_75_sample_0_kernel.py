import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    bool bias_enabled,
    const float* __restrict__ bias,
    int H_out,
    int W_out
) {
    int n = blockIdx.x / groups;
    int group = blockIdx.x % groups;
    int c_out = blockIdx.y;
    int h_out = blockIdx.z;
    int w_out = threadIdx.x;

    if (n >= batch_size || c_out >= out_channels || h_out >= H_out || w_out >= W_out) return;

    int c_in = c_out * groups;
    int input_h_start = h_out * stride_h - padding_h;
    int input_w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_h = input_h_start + kh * dilation_h;
            int input_w = input_w_start + kw * dilation_w;

            if (input_h >= 0 && input_h < in_channels && input_w >= 0 && input_w < kernel_w) {
                int input_idx = n * in_channels * kernel_h * kernel_w + c_in * kernel_h * kernel_w + kh * kernel_w + kw;
                float val = input[input_idx];
                sum += val * weight[c_out * in_channels * kernel_h * kernel_w + c_in * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    if (bias_enabled) sum += bias[c_out];

    output[n * out_channels * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int out_channels = weight.size(0);
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_blocks = batch_size * out_channels * H_out * W_out;
    int threads_per_block = 256;
    int grid_size = (total_blocks + threads_per_block - 1) / threads_per_block;

    bool bias_enabled = bias.defined();

    conv_transpose2d_kernel<<<grid_size, threads_per_block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        groups,
        bias_enabled,
        bias_enabled ? bias.const_data_ptr<float>() : nullptr,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose2d_ext = load_inline(
    name='conv_transpose2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation

        return conv_transpose2d_ext.conv_transpose2d_cuda(
            x,
            self.weight,
            self.bias if self.bias else torch.empty(0),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w,
            self.groups
        )