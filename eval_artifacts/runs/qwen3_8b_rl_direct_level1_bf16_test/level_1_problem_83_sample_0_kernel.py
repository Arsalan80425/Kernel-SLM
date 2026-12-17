import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for depthwise convolution with asymmetric kernel
source = """
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    float* output,
    int in_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int batch_size,
    int input_height,
    int input_width,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * output_height * output_width) return;

    // Calculate output indices
    int b = idx / (in_channels * output_height * output_width);
    int c = (idx / (output_height * output_width)) % in_channels;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input window start positions
    int start_h = h * stride - padding;
    int start_w = w * stride - padding;

    // Apply dilation
    start_h += (dilation - 1) * (kernel_size - 1) / 2;
    start_w += (dilation - 1) * (kernel_size - 1) / 2;

    // Check if window is within bounds
    if (start_h < 0 || start_h + kernel_size > input_height || start_w < 0 || start_w + kernel_size > input_width) {
        output[idx] = 0.0f;
        return;
    }

    // Compute sum of input window
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = start_h + kh * dilation;
            int input_w = start_w + kw * dilation;
            sum += input[b * in_channels * input_height * input_width + c * input_height * input_width + input_h * input_width + input_w];
        }
    }

    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    // Calculate output dimensions
    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, in_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * in_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        batch_size,
        input_height,
        input_width,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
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
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv2d.depthwise_conv2d_cuda(x, self.kernel_size, self.stride, self.padding, self.dilation)