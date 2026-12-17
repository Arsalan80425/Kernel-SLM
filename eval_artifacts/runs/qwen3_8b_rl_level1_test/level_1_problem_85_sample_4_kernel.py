import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for depthwise separable convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weights,
    float* output,
    int N,
    int C,
    int H_in,
    int W_in,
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
    int channels,
    int kernel_elements,
    bool has_bias,
    float* bias,
    int H_out_total,
    int W_out_total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out_total * W_out_total) return;

    // Calculate output indices
    int n = idx / (C * H_out_total * W_out_total);
    int remainder = idx % (C * H_out_total * W_out_total);
    int c = remainder / (H_out_total * W_out_total);
    remainder %= (H_out_total * W_out_total);
    int h_out = remainder / W_out_total;
    int w_out = remainder % W_out_total;

    // Input window parameters
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Check if window is within bounds
    if (h_start < 0 || w_start < 0 || 
        h_start + kernel_h * dilation_h > H_in || 
        w_start + kernel_w * dilation_w > W_in) {
        output[idx] = 0.0f;
        return;
    }

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh * dilation_h;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw * dilation_w;
            int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weights[kh * kernel_w + kw];
        }
    }

    if (has_bias) sum += bias[c];

    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weights,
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
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    int kernel_elements = kernel_h * kernel_w;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weights.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        C, kernel_elements,
        bias.defined(), bias.const_data_ptr<float>(),
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weights, torch::Tensor bias, 
                                   int kernel_h, int kernel_w, int stride_h, int stride_w, 
                                   int padding_h, int padding_w, int dilation_h, int dilation_w);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, 
                 stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, 
                 dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, (kernel_size_h, kernel_size_w), 
                               stride=(stride_h, stride_w), padding=(padding_h, padding_w), 
                               dilation=(dilation_h, dilation_w), groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h = self.conv2d.kernel_size[0]
        kernel_w = self.conv2d.kernel_size[1]
        stride_h = self.conv2d.stride[0]
        stride_w = self.conv2d.stride[1]
        padding_h = self.conv2d.padding[0]
        padding_w = self.conv2d.padding[1]
        dilation_h = self.conv2d.dilation[0]
        dilation_w = self.conv2d.dilation[1]
        bias = self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0)
        
        return depthwise_conv2d.depthwise_conv2d_cuda(
            x, self.conv2d.weight, bias, kernel_h, kernel_w, stride_h, stride_w, 
            padding_h, padding_w, dilation_h, dilation_w
        )