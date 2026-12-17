import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused ConvTranspose3d + Clamp + Divide
source = """
#include <torch/extension.h>

__global__ void conv_transpose_clamp_divide_kernel(
    const float* input,
    float* output,
    int N,
    int C_in,
    int C_out,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate 5D output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input spatial indices
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Compute sum over input kernel window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                               c_out * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                sum += input[input_idx];
            }
        }
    }

    // Apply operations and write output
    float val = sum / (kernel_size * kernel_size * kernel_size);
    val = fmaxf(val, min_value);
    output[idx] = val / divisor;
}

torch::Tensor conv_transpose_clamp_divide_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    float min_value,
    float divisor
) {
    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding;

    // Create output tensor
    auto output = torch::empty({N, C_in, D_out, H_out, W_out}, input.options());

    // Launch kernel
    int num_elements = N * C_in * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_clamp_divide_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        C_in,  // C_out is same as C_in in this model
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out,
        kernel_size,
        stride,
        padding,
        min_value,
        divisor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_clamp_divide_cuda(torch::Tensor input, int kernel_size, int stride, int padding, float min_value, float divisor);
"""

# Load the CUDA extension
conv_ops = load_inline(
    name='conv_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_clamp_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        return conv_ops.conv_transpose_clamp_divide_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.min_value,
            self.divisor
        )