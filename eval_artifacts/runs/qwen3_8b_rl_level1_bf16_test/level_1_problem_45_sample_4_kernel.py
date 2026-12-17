import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(const float* input, float* output, 
                                 int N, int C, int H, int W,
                                 int kernel_h, int kernel_w,
                                 int stride_h, int stride_w,
                                 int padding_h, int padding_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Calculate output indices
    int n = idx / (C * H * W);
    int remaining = idx % (C * H * W);
    int c = remaining / (H * W);
    remaining %= H * W;
    int h_out = remaining / W;
    int w_out = remaining % W;

    // Calculate input window start positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Check if window is within bounds
    if (h_start < 0 || w_start < 0 || 
        h_start + kernel_h > H || w_start + kernel_w > W) {
        output[idx] = 0.0f;
        return;
    }

    // Sum all elements in window
    float sum = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int input_h = h_start + i;
            int input_w = w_start + j;
            sum += input[((n * C + c) * H + input_h) * W + input_w];
        }
    }

    output[idx] = sum / (kernel_h * kernel_w);
}

torch::Tensor avg_pool2d_cuda(torch::Tensor input, 
                              int kernel_h, int kernel_w,
                              int stride_h, int stride_w,
                              int padding_h, int padding_w) {
    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    // Calculate output dimensions
    int H_out = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W + 2 * padding_w - kernel_w) / stride_w + 1;
    
    // Create output tensor
    torch::Tensor output = torch::empty({N, C, H_out, W_out}, input.options());
    
    // Launch kernel
    int num_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool2d_cuda(torch::Tensor input, 
                              int kernel_h, int kernel_w,
                              int stride_h, int stride_w,
                              int padding_h, int padding_w);
"""

# Compile and load the CUDA extension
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
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h = self.kernel_size
        kernel_w = self.kernel_size
        stride_h = self.stride
        stride_w = self.stride
        padding_h = self.padding
        padding_w = self.padding
        
        return avg_pool2d_cuda.avg_pool2d_cuda(
            x, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w
        )