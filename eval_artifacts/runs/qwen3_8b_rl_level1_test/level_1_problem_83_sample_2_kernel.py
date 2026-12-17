import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose and Pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C * H_out * W_out);
    int rem = idx % (C * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem %= H_out * W_out;
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Compute input window
    int h_start = h_out * stride_h - padding_h;
    int h_end = h_start + kernel_h * dilation_h;
    int w_start = w_out * stride_w - padding_w;
    int w_end = w_start + kernel_w * dilation_w;

    // Apply pooling
    float sum = 0.0f;
    for (int h = h_start; h < h_end; h += dilation_h) {
        for (int w = w_start; w < w_end; w += dilation_w) {
            if (h >= 0 && h < H_in && w >= 0 && w < W_in) {
                int input_idx = n * C * H_in * W_in + c * H_in * W_in + h * W_in + w;
                sum += input[input_idx];
            }
        }
    }

    // Apply convolution and pooling
    float val = sum / (kernel_h * kernel_w);
    if (bias) val += bias[c * group];
    output[idx] = val;
}

torch::Tensor fused_conv_transpose_pool_cuda(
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
    int dilation_w
) {
    int B = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({B, C, H_out, W_out}, input.options());
    int total_elements = B * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H_in, W_in,
        H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_pool_cuda(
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
    int dilation_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_pool_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv2d.kernel_size
        stride_h, stride_w = self.conv2d.stride
        padding_h, padding_w = self.conv2d.padding
        dilation_h, dilation_w = self.conv2d.dilation
        
        return fused_ops.fused_conv_transpose_pool_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w
        )