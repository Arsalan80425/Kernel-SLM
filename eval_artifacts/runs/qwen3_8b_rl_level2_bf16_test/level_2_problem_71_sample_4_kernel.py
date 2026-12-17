import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + Div + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void conv_div_leaky_relu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* divisor,
    float* output,
    int input_channels,
    int output_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int output_h,
    int output_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_h * output_w * batch_size * output_channels) return;

    int ow = index % output_w;
    int oh = (index / output_w) % output_h;
    int bc = (index / (output_h * output_w)) % output_channels;
    int batch = index / (output_h * output_w * output_channels);

    int start_h = oh * stride - padding;
    int start_w = ow * stride - padding;

    float sum = 0.0f;
    for (int ch = 0; ch < input_channels; ++ch) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int h = start_h + kh;
                int w = start_w + kw;
                if (h >= 0 && h < input_height && w >= 0 && w < input_width) {
                    int input_idx = batch * input_channels * input_height * input_width +
                                    ch * input_height * input_width +
                                    h * input_width +
                                    w;
                    sum += input[input_idx] * weight[ch * kernel_size * kernel_size + kh * kernel_size + kw];
                }
            }
        }
    }
    sum += bias[bc];

    float div = divisor[0];
    float val = sum / div;
    float slope = 0.01f;
    output[index] = (val > 0) ? val : val * slope;
}

torch::Tensor conv_div_leaky_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor divisor,
    int kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_channels = weight.size(0);
    int output_h = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_h, output_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_div_leaky_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        divisor.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_div_leaky_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor divisor,
    int kernel_size,
    int stride,
    int padding
);
"""

# Compile and load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_div_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return conv_ext.conv_div_leaky_relu_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            torch.tensor([self.divisor], device=x.device),
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )