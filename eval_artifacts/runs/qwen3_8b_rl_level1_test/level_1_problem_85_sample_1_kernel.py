import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int i = rem / W_out;
    int j = rem % W_out;

    // Calculate input indices
    int c_in = c_out * groups;
    int input_h_start = i * stride_h - padding_h;
    int input_w_start = j * stride_w - padding_w;
    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = input_h_start + kh * dilation_h;
        if (input_h < 0 || input_h >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = input_w_start + kw * dilation_w;
            if (input_w < 0 || input_w >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + input_h * W_in + input_w;
            sum += input[input_idx] * weight[kh * kernel_w + kw];
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + i * W_out + j;
    output[output_idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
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
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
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
        C_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
depthwise_conv2d = load_inline(
    name='depthwise_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, (kernel_size_h, kernel_size_w), stride=(stride_h, stride_w), padding=(padding_h, padding_w), dilation=(dilation_h, dilation_w), groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv2d.depthwise_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )