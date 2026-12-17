import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 2D Max Pooling
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, int N, int C, int H_in, int W_in, 
                                 int H_out, int W_out, int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * H_out * W_out);
    int rem = idx % (C * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int i = rem / W_out;
    int j = rem % W_out;

    // Calculate input window start
    int start_h = i * stride - padding;
    int start_w = j * stride - padding;

    // Apply dilation
    start_h += (dilation - 1) * (kernel_size - 1);
    start_w += (dilation - 1) * (kernel_size - 1);

    float max_val = -INFINITY;

    // Iterate over kernel window
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = start_h + kh * dilation;
        if (h_in < 0 || h_in >= H_in) continue;
        
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = start_w + kw * dilation;
            if (w_in < 0 || w_in >= W_in) continue;

            int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            max_val = fmaxf(max_val, input[input_idx]);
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

    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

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
maxpool2d_ext = load_inline(
    name='maxpool2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool2d_ext.maxpool2d_cuda(x, 
                                           self.maxpool.kernel_size[0], 
                                           self.maxpool.stride[0], 
                                           self.maxpool.padding[0], 
                                           self.maxpool.dilation[0])