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
    for (int k = 0; k < kernel_size; ++k) {
        int h_in_start = h_out * stride - k;
        if (h_in_start < padding) h_in_start = 0;
        if (h_in_start >= input_height) break;
        for (int c_in = 0; c_in < input_channels; ++c_in) {
            float val = input[c_in * input_height * input_width + h_in_start * input_width + w_out];
            sum += val;
        }
    }

    float val = sum / divisor;
    output[idx] = val > 0 ? val : val * negative_slope;
}

torch::Tensor conv_div_leaky_relu_cuda(
    torch::Tensor input, int input_channels, int output_channels,
    int kernel_size, int stride, int padding, float divisor, float negative_slope
) {
    auto output = torch::empty_like(input);
    int total_elements = output_channels * input_height * input_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_div_leaky_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        input_channels, output_channels,
        input_height, input_width,
        kernel_size, stride, padding,
        divisor, negative_slope
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_div_leaky_relu_cuda(
    torch::Tensor input, int input_channels, int output_channels,
    int kernel_size, int stride, int padding, float divisor, float negative_slope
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
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return conv_ext.conv_div_leaky_relu_cuda(
            x, self.conv.in_channels, self.conv.out_channels,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0],
            self.divisor, 0.01
        )