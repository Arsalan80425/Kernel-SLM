import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused max pooling
source = """
#include <torch/extension.h>

__global__ void max_pool1d_kernel(const float* input, float* output, 
                                int N, int C, int L_in, int L_out,
                                int kernel_size, int stride, 
                                int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * L_out) return;

    // Calculate output indices
    int n = idx / (C * L_out);
    int remainder = idx % (C * L_out);
    int c = remainder / L_out;
    int l_out = remainder % L_out;

    // Calculate input window start position
    int l_start = l_out * stride - padding;
    int l_end = l_start + dilation * (kernel_size - 1) + 1;
    
    // Find maximum in window
    float max_val = -INFINITY;
    for(int i = l_start; i < l_end; i += dilation) {
        if(i < 0 || i >= L_in) continue;
        int input_idx = n * C * L_in + c * L_in + i;
        max_val = fmaxf(max_val, input[input_idx]);
    }
    
    output[idx] = max_val;
}

torch::Tensor max_pool1d_cuda(torch::Tensor input, 
                             int kernel_size, 
                             int stride, 
                             int padding, 
                             int dilation) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D tensor");
    int N = input.size(0);
    int C = input.size(1);
    int L_in = input.size(2);
    
    // Compute output dimensions
    int L_out = (L_in + 2*padding - dilation*(kernel_size-1) -1)/stride + 1;
    auto output = torch::empty({N, C, L_out}, input.options());
    
    int total_elements = N * C * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size -1) / block_size;
    
    max_pool1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, L_in, L_out,
        kernel_size, stride,
        padding, dilation
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor max_pool1d_cuda(torch::Tensor input, 
                             int kernel_size, 
                             int stride, 
                             int padding, 
                             int dilation);
"""

# Load CUDA extension
max_pool1d_ext = load_inline(
    name='max_pool1d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size=kernel_size, 
                                   stride=stride if stride is not None else kernel_size, 
                                   padding=padding, 
                                   dilation=dilation, 
                                   return_indices=return_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.maxpool.kernel_size
        stride = self.maxpool.stride
        padding = self.maxpool.padding
        dilation = self.maxpool.dilation
        return max_pool1d_ext.max_pool1d_cuda(x, kernel_size, stride, padding, dilation)