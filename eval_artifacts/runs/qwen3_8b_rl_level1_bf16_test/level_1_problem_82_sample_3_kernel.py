import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv_kernel(
    const float* input,
    float* output,
    int in_channels,
    int kernel_size,
    int stride,
    int padding,
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = in_channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (in_channels * output_h * output_w);
    int remaining = idx % (in_channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining = remaining % (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    // Calculate input window
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh;
            int w_in = w_start + kw;
            if (h_in >= 0 && h_in < input_h && w_in >= 0 && w_in < input_w) {
                int input_idx = n * in_channels * input_h * input_w +
                                c * input_h * input_w +
                                h_in * input_w +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    int output_idx = n * in_channels * output_h * output_w +
                     c * output_h * output_w +
                     h_out * output_w +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor depthwise_conv_cuda(
    torch::Tensor input,
    int in_channels,
    int kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({batch_size, in_channels, output_h, output_w}, input.options());
    
    int total_elements = input.size(0) * in_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        kernel_size,
        stride,
        padding,
        input_h,
        input_w,
        output_h,
        output_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv_cuda(torch::Tensor input, int in_channels, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
depthwise_conv_extension = load_inline(
    name='depthwise_conv_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv_extension.depthwise_conv_cuda(
            x,
            self.in_channels,
            self.kernel_size,
            self.stride,
            self.padding
        )