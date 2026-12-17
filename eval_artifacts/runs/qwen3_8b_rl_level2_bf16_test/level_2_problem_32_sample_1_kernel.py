import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Min + Scale
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_kernel(const float* input, float* output, int B, int C_in, int H_in, int W_in, int kernel_size, float scale_factor, int C_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = idx / (H_out * W_out);
    int remainder = idx % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Compute input indices for the current output position
    int h_in_start = h_out * kernel_size;
    int w_in_start = w_out * kernel_size;
    float min_val = INFINITY;

    // Apply kernel and scale
    for (int c_out = 0; c_out < C_out; ++c_out) {
        int h_in_end = h_in_start + kernel_size;
        int w_in_end = w_in_start + kernel_size;

        // ConvTranspose sum
        float sum = 0.0f;
        for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
            for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                if (h_in < H_in && w_in < W_in) {
                    int input_idx = b * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                    sum += input[input_idx];
                }
            }
        }

        // Apply scale and find min
        float val = sum * scale_factor;
        min_val = fminf(min_val, val);
    }

    // Write result
    int output_idx = b * C_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = min_val;
}

torch::Tensor fused_conv_min_cuda(torch::Tensor input, int kernel_size, float scale_factor) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = kernel_size * kernel_size;
    int H_out = H_in / kernel_size;
    int W_out = W_in / kernel_size;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int total_elements = B * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_min_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C_in, H_in, W_in,
        kernel_size,
        scale_factor,
        C_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_cuda(torch::Tensor input, int kernel_size, float scale_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_conv_min_cuda(x, self.conv.kernel_size[0], self.scale_factor)