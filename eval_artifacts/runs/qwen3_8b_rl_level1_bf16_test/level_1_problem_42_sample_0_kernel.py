import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MaxPool2d
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, int N, int C, int H_in, int W_in, int H_out, int W_out, 
                                 int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Calculate 4D indices from linear index
    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    // Calculate input window start positions
    int h_start = i * stride - padding;
    int w_start = j * stride - padding;
    float max_val = -INFINITY;

    for (int dh = 0; dh < kernel_size; ++dh) {
        int h_in = h_start + dh * dilation;
        if (h_in < 0 || h_in >= H_in) continue;
        
        for (int dw = 0; dw < kernel_size; ++dw) {
            int w_in = w_start + dw * dilation;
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
    
    // Calculate output dimensions
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    maxpool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_size, stride, padding, dilation
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool_cuda = load_inline(
    name='maxpool_cuda',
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
        return maxpool_cuda.maxpool2d_cuda(x, 
                                          self.maxpool.kernel_size[0], 
                                          self.maxpool.stride[0], 
                                          self.maxpool.padding[0], 
                                          self.maxpool.dilation[0])