import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Div + LeakyReLU
source = """
#include <torch/extension.h>

__global__ void conv_div_leaky_relu_kernel(
    const float* input, float* output,
    int input_channels, int output_channels,
    int input_height, int input_width,
    int kernel_size, int stride, int padding,
    float divisor, float negative_slope
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_channels * input_height * input_width;
    if (idx >= total_elements) return;

    int c_out = idx / (input_height * input_width);
    int remainder = idx % (input_height * input_width);
    int h_out = remainder / input_width;
    int w_out = remainder % input_width;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int h_in = h_out * stride - padding + i;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int j = 0; j < kernel_size; ++j) {
            int w_in = w_out * stride - padding + j;
            if (w_in < 0 || w_in >= input_width) continue;
            int input_idx = c_out * input_channels * input_height * input_width +
                            i * input_channels * input_height * input_width +
                            j * input_channels * input_height * input_width +
                            h_in * input_channels * input_width +
                            w_in * input_channels;
            sum += input[input_idx];
        }
    }

    float val = sum / divisor;
    output[idx] = val > 0 ? val : val * negative_slope;
}

torch::Tensor conv_div_leaky_relu_cuda(
    torch::Tensor input, int output_channels, int kernel_size, int stride, int padding,
    float divisor, float negative_slope
) {
    auto output = torch::empty({input.size(0), output_channels, input.size(2), input.size(3)}, input.options());
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_div_leaky_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(1),
        output_channels,
        input.size(2),
        input.size(3),
        kernel_size,
        stride,
        padding,
        divisor,
        negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_div_leaky_relu_cuda(
    torch::Tensor input, int output_channels, int kernel_size, int stride, int padding,
    float divisor, float negative_slope
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_div_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return conv_ext.conv_div_leaky_relu_cuda(
            x, self.conv.out_channels, self.conv.kernel_size[0], self.conv.stride[0],
            self.conv.padding[0], self.divisor, 0.01
        )