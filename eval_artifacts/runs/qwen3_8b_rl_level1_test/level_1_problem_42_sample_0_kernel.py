import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 2D Max Pooling
source = """
#include <torch/extension.h>

__global__ void max_pool2d_kernel(const float* input, float* output, 
                                  int kernel_size, int stride, int padding, int dilation,
                                  int N, int C, int H, int W,
                                  int H_out, int W_out) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * H_out * W_out) return;

    // Decompose index into 4D coordinates
    int n = index / (C * H_out * W_out);
    int remainder = index % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    // Calculate window start positions
    int h_start = i * stride - padding;
    int w_start = j * stride - padding;

    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh * dilation;
        if (h_in < 0 || h_in >= H) continue;
        
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_start + kw * dilation;
            if (w_in < 0 || w_in >= W) continue;
            
            int input_idx = n * C * H * W + c * H * W + h_in * W + w_in;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }
    output[index] = max_val;
}

torch::Tensor max_pool2d_cuda(torch::Tensor input, 
                             int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], H = sizes[2], W = sizes[3];
    
    int H_out = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    max_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size, stride, padding, dilation,
        N, C, H, W,
        H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor max_pool2d_cuda(torch::Tensor input, 
                             int kernel_size, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
max_pool_cuda = load_inline(
    name='max_pool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_pool_cuda.max_pool2d_cuda(x, 
                                            self.maxpool.kernel_size[0], 
                                            self.maxpool.stride[0], 
                                            self.maxpool.padding[0], 
                                            self.maxpool.dilation[0])