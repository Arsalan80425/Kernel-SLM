import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D Max Pooling
source = """
#include <torch/extension.h>

__global__ void maxpool3d_kernel(const float* input, float* output, int N, int C, int D_in, int H_in, int W_in, int D_out, int H_out, int W_out, int kernel_size, int stride, int padding, int dilation) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * D_out * H_out * W_out) return;

    int n = index / (C * D_out * H_out * W_out);
    int remaining = index % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining = remaining % (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining = remaining % (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int d_start = d_out * stride - padding;
    int d_end = d_start + kernel_size * dilation - 1;
    int h_start = h_out * stride - padding;
    int h_end = h_start + kernel_size * dilation - 1;
    int w_start = w_out * stride - padding;
    int w_end = w_start + kernel_size * dilation - 1;

    d_start = max(0, d_start);
    d_end = min(D_in, d_end);
    h_start = max(0, h_start);
    h_end = min(H_in, h_end);
    w_start = max(0, w_start);
    w_end = min(W_in, w_end);

    float max_val = -INFINITY;
    for (int d = d_start; d <= d_end; d += dilation) {
        for (int h = h_start; h <= h_end; h += dilation) {
            for (int w = w_start; w <= w_end; w += dilation) {
                int input_idx = n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + d * H_in * W_in + h * W_in + w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[index] = max_val;
}

torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in, D_out, H_out, W_out,
        kernel_size, stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool3d = load_inline(
    name='maxpool3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.ceil_mode = ceil_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool3d.maxpool3d_cuda(x, self.kernel_size, self.stride, self.padding, self.dilation)