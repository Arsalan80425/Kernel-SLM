import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for max pooling
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, 
                                int N, int C, int H_in, int W_in,
                                int H_out, int W_out,
                                int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    int max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        int h_in = h_in_start + i * dilation;
        for (int j = 0; j < kernel_size; ++j) {
            int w_in = w_in_start + j * dilation;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int num_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    maxpool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool2d_extension = load_inline(
    name='maxpool2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x):
        return maxpool2d_extension.maxpool2d_cuda(x, 
                                                  self.maxpool.kernel_size[0], 
                                                  self.maxpool.stride[0], 
                                                  self.maxpool.padding[0], 
                                                  self.maxpool.dilation[0])