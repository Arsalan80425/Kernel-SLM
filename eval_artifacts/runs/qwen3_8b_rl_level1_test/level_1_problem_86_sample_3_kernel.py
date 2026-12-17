import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for depthwise and pointwise convolutions
source = """
#include <torch/extension.h>

__global__ void depthwise_conv_kernel(const float* input, float* output, 
                                      const float* weight, float* bias,
                                      int batch_size, int in_channels,
                                      int input_h, int input_w, int kernel_h, int kernel_w,
                                      int stride_h, int stride_w, int padding_h, int padding_w,
                                      int dilation_h, int dilation_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * input_h * input_w) return;

    int n = idx / (in_channels * input_h * input_w);
    int c = (idx / (input_h * input_w)) % in_channels;
    int h = (idx / input_w) % input_h;
    int w = idx % input_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_start = h + kh * dilation_h - padding_h;
        if (h_start < 0 || h_start >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_start = w + kw * dilation_w - padding_w;
            if (w_start < 0 || w_start >= input_w) continue;
            sum += input[((n * in_channels + c) * input_h + h_start) * input_w + w_start] *
                   weight[(kh * kernel_w + kw) * in_channels + c];
        }
    }
    sum += bias[c];
    output[idx] = sum;
}

__global__ void pointwise_conv_kernel(const float* input, float* output, 
                                      const float* weight, float* bias,
                                      int batch_size, int in_channels,
                                      int height_out, int width_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * height_out * width_out) return;

    int n = idx / (in_channels * height_out * width_out);
    int c = (idx / (height_out * width_out)) % in_channels;
    int h = (idx / width_out) % height_out;
    int w = idx % width_out;

    float sum = 0.0f;
    for (int i = 0; i < in_channels; ++i) {
        sum += input[((n * in_channels + i) * height_out * width_out + h * width_out + w) * in_channels + c] * weight[i];
    }
    sum += bias[c];
    output[idx] = sum;
}

torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_size, int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_h = stride;
    int stride_w = stride;
    int padding_h = padding;
    int padding_w = padding;
    int dilation_h = dilation;
    int dilation_w = dilation;

    auto output = torch::empty({batch_size, in_channels, input_h, input_w}, input.options());
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        batch_size, in_channels, input_h, input_w, kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w
    );
    return output;
}

torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_size) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int height_out = input_h;
    int width_out = input_w;

    auto output = torch::empty({batch_size, weight.size(0), height_out, width_out}, input.options());
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        batch_size, in_channels, height_out, width_out
    );
    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_size, int stride, int padding, int dilation);
torch::Tensor pointwise_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv_cuda', 'pointwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = custom_ops.depthwise_conv_cuda(x, self.depthwise.weight, self.depthwise.bias,
                                           self.depthwise.kernel_size[0], self.depthwise.stride,
                                           self.depthwise.padding, self.depthwise.dilation)
        x = custom_ops.pointwise_conv_cuda(x, self.pointwise.weight, self.pointwise.bias,
                                           self.pointwise.kernel_size[0])
        return x