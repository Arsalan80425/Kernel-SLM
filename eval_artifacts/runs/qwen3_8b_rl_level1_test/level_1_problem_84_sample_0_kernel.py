import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Conv2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(const float* input, const float* weight, float* output,
                                   int batch_size, int in_channels, int out_channels,
                                   int kernel_size, int stride, int padding,
                                   int input_h, int input_w, int output_h, int output_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_h * output_w) return;

    // Calculate output indices
    int n = idx / (output_h * output_w);
    int hw_idx = idx % (output_h * output_w);
    int h_out = hw_idx / output_w;
    int w_out = hw_idx % output_w;

    float sum = 0.0f;

    // Apply padding to input indices
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Process each input channel
    for (int c = 0; c < in_channels; ++c) {
        // Calculate input window bounds
        int h_in_end = h_in_start + kernel_size;
        int w_in_end = w_in_start + kernel_size;

        // Check if window is within input bounds
        if (h_in_start < 0 || h_in_end > input_h || w_in_start < 0 || w_in_end > input_w) {
            continue;
        }

        // Calculate input indices with padding
        int input_n = n;
        int input_c = c;
        int input_h_start = h_in_start;
        int input_w_start = w_in_start;

        // Load weight for current channel
        float weight_val = weight[c * kernel_size * kernel_size];

        // Apply convolution
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int input_h_idx = input_h_start + i;
                int input_w_idx = input_w_start + j;

                // Calculate input element index
                int input_idx = input_n * in_channels * input_h * input_w +
                               input_c * input_h * input_w +
                               input_h_idx * input_w +
                               input_w_idx;

                // Add contribution to sum
                sum += input[input_idx] * weight_val;
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    
    // Calculate output dimensions
    int kernel_size = weight.size(2);
    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;
    
    // Create output tensor
    auto output = torch::empty({batch_size, in_channels, output_h, output_w}, input.options());

    // Launch kernel
    int total_elements = batch_size * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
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
torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding);
"""

# Load the CUDA extension
fused_conv2d = load_inline(
    name='fused_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv2d.fused_conv2d_cuda(x, self.conv2d.weight, self.conv2d.stride[0], self.conv2d.padding[0])