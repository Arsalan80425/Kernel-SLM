import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused max pooling 1D
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(const float* input, float* output, 
                                int kernel_size, int stride, int padding, 
                                int dilation, int N, int C, int L, int L_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * L_out) return;
    
    // Calculate output indices
    int n = idx / (C * L_out);
    int remaining = idx % (C * L_out);
    int c = remaining / L_out;
    int l_out = remaining % L_out;
    
    // Calculate input window start position
    int l_start = l_out * stride - padding;
    
    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        int l_in = l_start + i * dilation;
        if (l_in < 0 || l_in >= L) continue;
        max_val = fmaxf(max_val, input[n * C * L + c * L + l_in]);
    }
    output[idx] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor input, 
                             int kernel_size, 
                             int stride, 
                             int padding, 
                             int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int L = input.size(2);
    
    int L_out = (L + 2*padding - dilation*(kernel_size-1) -1) / stride + 1;
    auto output = torch::empty({N, C, L_out}, input.options());
    
    const int block_size = 256;
    int num_blocks = (N * C * L_out + block_size - 1) / block_size;
    
    maxpool1d_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        kernel_size, stride, padding, dilation,
        N, C, L, L_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool1d_cuda(torch::Tensor input, 
                             int kernel_size, 
                             int stride, 
                             int padding, 
                             int dilation);
"""

# Compile and load the CUDA extension
maxpool1d_ext = load_inline(
    name='maxpool1d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool1d_ext.maxpool1d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation
        )