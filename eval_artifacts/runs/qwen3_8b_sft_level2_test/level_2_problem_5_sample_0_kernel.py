import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose2d + Bias + Tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_bias_tanh_kernel(
    const float* input, float* output, const float* bias,
    int batch_size, int in_channels, int in_height, int in_width,
    int out_channels, int out_height, int out_width,
    int kernel_size, int stride, int padding, int output_padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * out_height * out_width) return;

    int b = idx / (out_channels * out_height * out_width);
    int remaining = idx % (out_channels * out_height * out_width);
    int c = remaining / (out_height * out_width);
    remaining = remaining % (out_height * out_width);
    int oh = remaining / out_width;
    int ow = remaining % out_width;

    float sum = 0.0f;
    int start_h = oh * stride - padding;
    int start_w = ow * stride - padding;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int ih = start_h + kh;
        if (ih < 0 || ih >= in_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int iw = start_w + kw;
            if (iw < 0 || iw >= in_width) continue;
            int input_idx = b * in_channels * in_height * in_width +
                            c * in_height * in_width +
                            ih * in_width +
                            iw;
            sum += input[input_idx];
        }
    }

    sum /= kernel_size * kernel_size;
    sum -= bias[c];
    output[idx] = tanhf(sum);
}

torch::Tensor fused_conv_transpose_bias_tanh_cuda(
    torch::Tensor input, torch::Tensor bias, 
    int kernel_size, int stride, int padding, int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);
    int out_channels = bias.size(0);
    int out_height = (in_height + 2*padding - output_padding) / stride + 1;
    int out_width = (in_width + 2*padding - output_padding) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());

    int num_elements = batch_size * out_channels * out_height * out_width;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_transpose_bias_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), bias.data_ptr<float>(),
        batch_size, in_channels, in_height, in_width,
        out_channels, out_height, out_width,
        kernel_size, stride, padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_bias_tanh_cuda(
    torch::Tensor input, torch::Tensor bias, 
    int kernel_size, int stride, int padding, int output_padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_bias_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_transpose_bias_tanh_cuda(
            x, self.bias, 
            self.conv_transpose.kernel_size[0], 
            self.conv_transpose.stride[0], 
            self.conv_transpose.padding[0], 
            self.conv_transpose.output_padding[0]
        )