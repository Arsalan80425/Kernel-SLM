import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused ConvTranspose2d and bias
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_bias_kernel(
    const float* input,
    const float* weight,
    float* output,
    const float* bias,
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

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in_group = C_in / groups;
    int c_in = c_out * c_in_group;
    int kernel_start_h = h_out * stride_h - padding_h;
    int kernel_start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h = kernel_start_h + kh * dilation_h;
        if (input_h < 0 || input_h >= H_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w = kernel_start_w + kw * dilation_w;
            if (input_w < 0 || input_w >= W_in) continue;
            int input_idx = n * C_in * H_in * W_in + c_in + input_h * W_in + input_w;
            sum += input[input_idx];
        }
    }

    sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor fused_conv2d_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int kernel_h = kernel_size[0];
    int kernel_w = kernel_size[1];
    int stride_h = stride[0];
    int stride_w = stride[1];
    int padding_h = padding[0];
    int padding_w = padding[1];
    int dilation_h = dilation[0];
    int dilation_w = dilation[1];

    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int num_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv2d_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
);
"""

# Load the CUDA extension
fused_conv2d_bias = load_inline(
    name='fused_conv2d_bias',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv2d.kernel_size
        stride = self.conv2d.stride
        padding = self.conv2d.padding
        dilation = self.conv2d.dilation
        groups = self.conv2d.groups
        bias = self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([])
        return fused_conv2d_bias.fused_conv2d_bias_cuda(
            x,
            self.conv2d.weight,
            bias,
            kernel_size,
            stride,
            padding,
            dilation,
            groups
        )