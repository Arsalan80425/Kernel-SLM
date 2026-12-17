import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for 3D Max Pooling
source = """
#include <torch/extension.h>

__global__ void max_pool3d_kernel(const float* input, float* output, 
                                 int N, int C, int D_in, int H_in, int W_in,
                                 int D_out, int H_out, int W_out,
                                 int kernel_d, int kernel_h, int kernel_w,
                                 int stride_d, int stride_h, int stride_w,
                                 int padding_d, int padding_h, int padding_w,
                                 int dilation_d, int dilation_h, int dilation_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remaining = idx % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window start positions
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Initialize max value with -infinity
    float max_val = -INFINITY;

    // Iterate over kernel window
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                // Apply dilation
                int d_in = d_start + kd * dilation_d;
                int h_in = h_start + kh * dilation_h;
                int w_in = w_start + kw * dilation_w;

                // Check if within bounds
                if (d_in < 0 || d_in >= D_in || h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
                    continue;
                }

                // Calculate input index
                int input_idx = n * C * D_in * H_in * W_in +
                               c * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, 
                             int kernel_size, 
                             int stride, 
                             int padding, 
                             int dilation) {
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int D_out = (D_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    // Launch kernel
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        dilation, dilation, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
max_pool3d = load_inline(
    name='max_pool3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool3d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices, ceil_mode=ceil_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.maxpool.kernel_size
        stride = self.maxpool.stride
        padding = self.maxpool.padding
        dilation = self.maxpool.dilation
        return max_pool3d.max_pool3d_cuda(x, kernel_size, stride, padding, dilation)