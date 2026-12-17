import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise + pointwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_channels,
    int kernel_size, int stride, int padding,
    int input_h, int input_w, int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * output_h * output_w) return;

    // Calculate batch, channel, output_y, output_x
    int bc = idx / (output_h * output_w);
    int batch = bc / in_channels;
    int channel = bc % in_channels;
    int output_y = idx / (output_h * output_w) % output_h;
    int output_x = idx % output_w;

    // Calculate input window start positions
    int input_y_start = output_y * stride - padding;
    int input_x_start = output_x * stride - padding;

    // Sum over kernel elements
    float sum = 0.0f;
    for (int ky = 0; ky < kernel_size; ++ky) {
        for (int kx = 0; kx < kernel_size; ++kx) {
            int input_y = input_y_start + ky;
            int input_x = input_x_start + kx;
            if (input_y >= 0 && input_y < input_h && input_x >= 0 && input_x < input_w) {
                sum += input[batch * in_channels * input_h * input_w +
                              channel * input_h * input_w +
                              input_y * input_w +
                              input_x] * weight[channel * kernel_size * kernel_size + ky * kernel_size + kx];
            }
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[channel];
    }

    output[batch * in_channels * output_h * output_w +
           channel * output_h * output_w +
           output_y * output_w +
           output_x] = sum;
}

torch::Tensor fused_conv2d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (channels, kernel_size, kernel_size, 1)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (channels,)");
    TORCH_CHECK(weight.size(0) == input.size(1), "Input channels must match weight channels");
    TORCH_CHECK(weight.size(2) == kernel_size, "Kernel size mismatch");
    TORCH_CHECK(weight.size(3) == 1, "Weight must be depthwise (channels, k, k, 1)");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    // Calculate output dimensions
    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    // Create output tensor
    auto output = torch::empty({batch_size, in_channels, output_h, output_w}, input.options());

    // Launch kernel
    int num_elements = batch_size * in_channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels,
        kernel_size, stride, padding,
        input_h, input_w, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_conv2d = load_inline(
    name='fused_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv2d.fused_conv2d_cuda(x, self.conv2d.weight, self.conv2d.bias, self.kernel_size, self.stride, self.padding)