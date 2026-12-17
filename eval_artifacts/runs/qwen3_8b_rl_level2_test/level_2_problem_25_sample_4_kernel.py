import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, min, and tanh operations
source = """
#include <torch/extension.h>

__global__ void conv_min_tanh_kernel(
    const float* input, 
    float* output, 
    int B, int C, int H_in, int W_in, 
    int kernel_size, int stride, int padding, 
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H_out * W_out) return;

    int b = idx / (H_out * W_out);
    int remaining = idx % (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int start_h = h_out * stride - padding;
    int start_w = w_out * stride - padding;

    float min_val = INFINITY;

    for (int c = 0; c < C; ++c) {
        int h_start = start_h + c * kernel_size;
        int w_start = start_w + c * kernel_size;

        for (int i = 0; i < kernel_size; ++i) {
            int h_in = h_start + i;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int j = 0; j < kernel_size; ++j) {
                int w_in = w_start + j;
                if (w_in < 0 || w_in >= W_in) continue;
                int input_idx = b * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];
                min_val = fminf(min_val, val);
            }
        }
    }

    float tanh_val = tanhf(min_val);
    output[idx] = tanh_val;
}

torch::Tensor conv_min_tanh_cuda(
    torch::Tensor input, 
    int kernel_size, 
    int stride, 
    int padding
) {
    int B = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({B, 1, H_out, W_out}, input.options());
    int total_elements = B * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_min_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H_in, W_in,
        kernel_size, stride, padding,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_min_tanh_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
conv_min_tanh_extension = load_inline(
    name='conv_min_tanh_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return conv_min_tanh_extension.conv_min_tanh_cuda(
            x, 
            self.conv.kernel_size[0], 
            self.conv.stride[0], 
            self.conv.padding[0]
        )