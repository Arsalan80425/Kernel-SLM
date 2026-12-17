import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, max pooling, logsumexp, and ReLU
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, int input_channels, int output_channels, 
                                 int batch_size, int input_depth, int input_height, int input_width, 
                                 int kernel_size, int stride, int padding, 
                                 int output_depth, int output_height, int output_width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_depth * output_height * output_width) return;

    // Decompose index into 5D coordinates
    int batch = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int channel = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    // Calculate input window coordinates
    int in_d_start = d * stride - padding;
    int in_h_start = h * stride - padding;
    int in_w_start = w * stride - padding;

    // Find max in input channels
    float max_val = -INFINITY;
    for (int c = 0; c < input_channels; ++c) {
        int in_idx = batch * input_channels * input_depth * input_height * input_width +
                     c * input_depth * input_height * input_width +
                     in_d_start * input_height * input_width +
                     in_h_start * input_width +
                     in_w_start;
        if (in_idx >= 0 && in_idx < input_channels * input_depth * input_height * input_width) {
            max_val = fmaxf(max_val, input[in_idx]);
        }
    }

    // Apply logsumexp and ReLU
    output[idx] = max_val > 0 ? logf(max_val) : 0.0f;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int input_channels = input.size(1);
    int output_channels = input_channels;
    int batch_size = input.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    // Calculate output dimensions
    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        batch_size,
        input_depth,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0])