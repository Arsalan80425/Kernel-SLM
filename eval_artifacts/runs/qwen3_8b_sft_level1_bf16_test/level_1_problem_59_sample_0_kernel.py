import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D convolution with kernel_size (k, k, 1)
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input, float* output,
    int kernel_size, int stride,
    int batch_size, int in_channels, int input_depth,
    int out_channels, int input_height, int input_width,
    int output_depth, int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (out_channels * output_height * output_width);
    int remaining = idx % (out_channels * output_height * output_width);
    int c_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input indices
    int d_in = 0;  // Since kernel_size_d=1, output_depth = input_depth
    int h_in = h_out * stride;
    int w_in = w_out * stride;

    // Apply kernel (k x k x 1)
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h = h_in + i;
            int w = w_in + j;
            if (h >= 0 && h < input_height && w >= 0 && w < input_width) {
                int input_idx = n * in_channels * input_depth * input_height * input_width +
                                c_out * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h * input_width +
                                w;
                sum += input[input_idx];
            }
        }
    }

    // Write output
    int output_idx = n * out_channels * output_depth * output_height * output_width +
                     c_out * output_depth * output_height * output_width +
                     d_in * output_height * output_width +
                     h_out * output_width +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    // Get input dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    // Calculate output dimensions
    int output_height = (input_height - kernel_size) / stride + 1;
    int output_width = (input_width - kernel_size) / stride + 1;
    int output_depth = input_depth;

    // Create output tensor
    auto output = torch::empty({batch_size, in_channels, output_depth, output_height, output_width}, input.options());

    // Launch kernel
    int total_threads = batch_size * in_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        stride,
        batch_size,
        in_channels,
        input_depth,
        in_channels,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int groups);
"""

# Load the CUDA extension
conv3d_cuda = load_inline(
    name='conv3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_cuda.conv3d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.groups
        )