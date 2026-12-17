import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + scale + min reduction
source = """
#include <torch/extension.h>

__global__ void conv_scale_min_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    float scale_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height * width;
    if (idx >= total_elements) return;

    // Calculate 4D indices
    int n = idx / (out_channels * height * width);
    int c_out = (idx / (height * width)) % out_channels;
    int h = (idx / width) % height;
    int w = idx % width;

    // Calculate input indices for all channels
    float min_val = INFINITY;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int input_idx = n * in_channels * height * width +
                        c_in * height * width +
                        h * width +
                        w;
        float val = input[input_idx] * scale_factor;
        min_val = fminf(min_val, val);
    }

    // Write output
    output[idx] = min_val;
}

torch::Tensor conv_scale_min_cuda(
    torch::Tensor input,
    int kernel_size,
    float scale_factor
) {
    // Get output dimensions
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = in_channels * kernel_size * kernel_size;

    // Calculate output shape
    auto output_shape = torch::Tensor({batch_size, out_channels, height, width});
    auto output = torch::empty(output_shape, input.options());

    // Launch kernel
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_scale_min_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height,
        width,
        scale_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_scale_min_cuda(torch::Tensor input, int kernel_size, float scale_factor);
"""

# Load the CUDA extension
conv_scale_min = load_inline(
    name='conv_scale_min',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_scale_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return conv_scale_min.conv_scale_min_cuda(
            x,
            self.conv.kernel_size[0],
            self.scale_factor
        )