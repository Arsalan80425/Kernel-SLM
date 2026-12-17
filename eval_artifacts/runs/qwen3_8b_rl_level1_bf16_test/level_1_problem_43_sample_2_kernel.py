import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D Max Pooling
source = """
#include <torch/extension.h>

__global__ void max_pool3d_kernel(const float* input, float* output, 
                                 int N, int C, int D_in, int H_in, int W_in,
                                 int D_out, int H_out, int W_out,
                                 int kernel_size, int stride, int padding, 
                                 int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Compute output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Compute input window start indices
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Apply dilation
    d_start += (d_out - 1) * dilation;
    h_start += (h_out - 1) * dilation;
    w_start += (w_out - 1) * dilation;

    // Compute window end indices
    int d_end = d_start + kernel_size * dilation;
    int h_end = h_start + kernel_size * dilation;
    int w_end = w_start + kernel_size * dilation;

    // Clamp to valid input range
    d_start = max(0, d_start);
    h_start = max(0, h_start);
    w_start = max(0, w_start);
    d_end = min(d_end, D_in);
    h_end = min(h_end, H_in);
    w_end = min(w_end, W_in);

    // Find maximum in the window
    float max_val = -INFINITY;
    for (int d = d_start; d < d_end; ++d) {
        for (int h = h_start; h < h_end; ++h) {
            for (int w = w_start; w < w_end; ++w) {
                int input_idx = n * C * D_in * H_in * W_in + 
                               c * D_in * H_in * W_in +
                               d * H_in * W_in +
                               h * W_in +
                               w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation) {
    // Validate input dimensions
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
    torch::Tensor output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    // Launch kernel
    int num_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    max_pool3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation);
"""

# Load the CUDA extension
max_pool3d_cuda = load_inline(
    name='max_pool3d_cuda',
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
        k = self.maxpool.kernel_size[0]
        s = self.maxpool.stride[0] if self.maxpool.stride[0] is not None else k
        p = self.maxpool.padding[0]
        d = self.maxpool.dilation[0]
        return max_pool3d_cuda.max_pool3d_cuda(x, k, s, p, d)