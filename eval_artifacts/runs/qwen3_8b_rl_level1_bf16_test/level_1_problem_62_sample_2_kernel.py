import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused ConvTranspose2d + Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    int kernel_size_h,
    int kernel_size_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output = N * C_out * H_out * W_out;
    if (idx >= total_output) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int i = remaining / W_out;
    int j = remaining % W_out;

    // Calculate input window
    int start_h = i * stride_h - padding_h;
    int start_w = j * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = start_h + kh * dilation_h;
            int w_in = start_w + kw * dilation_w;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + 
                              (c_out * C_in / groups) * H_in * W_in + 
                              h_in * W_in + w_in;
                sum += input[input_idx] * weight[kh * kernel_w + kw];
            }
        }
    }

    sum += (bias ? bias[c_out] : 0.0f);
    output[idx] = sum;
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size_h,
    int kernel_size_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = kernel_size_h;
    int kernel_w = kernel_size_w;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    int total_output = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_output + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        kernel_size_h,
        kernel_size_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size_h,
    int kernel_size_w,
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
conv_transpose_pool = load_inline(
    name='conv_transpose_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.stride_h = self.conv2d.stride[0]
        self.stride_w = self.conv2d.stride[1]
        self.padding_h = self.conv2d.padding[0]
        self.padding_w = self.conv2d.padding[1]
        self.dilation_h = self.conv2d.dilation[0]
        self.dilation_w = self.conv2d.dilation[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_pool.conv_transpose_pool_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.stride_h,
            self.stride_w,
            self.padding_h,
            self.padding_w,
            self.dilation_h,
            self.dilation_w,
            self.conv2d.groups
        )