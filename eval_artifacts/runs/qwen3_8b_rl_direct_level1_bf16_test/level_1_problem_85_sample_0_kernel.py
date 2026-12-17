import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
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
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_h * output_w) return;

    int b = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h = remaining / output_w;
    int w = remaining % output_w;

    int input_start_h = h * stride_h - padding_h;
    int input_start_w = w * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_hh = input_start_h + kh * dilation_h;
        if (input_hh < 0 || input_hh >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_ww = input_start_w + kw * dilation_w;
            if (input_ww < 0 || input_ww >= input_w) continue;
            int input_idx = b * in_channels * input_h * input_w + c * input_h * input_w + input_hh * input_w + input_ww;
            sum += input[input_idx] * weight[kh * kernel_w + kw];
        }
    }

    if (bias) {
        sum += bias[c];
    }

    int output_idx = b * out_channels * output_h * output_w + c * output_h * output_w + h * output_w + w;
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
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, in_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * in_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        in_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        input_h,
        input_w,
        output_h,
        output_w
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
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )