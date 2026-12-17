import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Average Pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(const float* input, float* output, 
                                  int N, int C, int H_in, int W_in,
                                  int H_out, int W_out,
                                  int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output = N * C * H_out * W_out;
    if (idx >= total_output) return;

    // Decompose index into n, c, h_out, w_out
    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start indices
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;
    
    // Compute sum of window elements
    float sum = 0.0f;
    for(int h = 0; h < kernel_size; ++h) {
        int h_in = h_start + h;
        if(h_in < 0 || h_in >= H_in) continue;
        for(int w = 0; w < kernel_size; ++w) {
            int w_in = w_start + w;
            if(w_in < 0 || w_in >= W_in) continue;
            int input_idx = n * C * H_in * W_in + 
                           c * H_in * W_in + 
                           h_in * W_in + 
                           w_in;
            sum += input[input_idx];
        }
    }
    
    // Write result to output
    output[idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool2d_cuda = load_inline(
    name='avg_pool2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.avg_pool.kernel_size[0]
        stride = self.avg_pool.stride[0] if self.avg_pool.stride[0] is not None else kernel_size
        padding = self.avg_pool.padding[0]
        return avg_pool2d_cuda.avg_pool2d_cuda(x, kernel_size, stride, padding)