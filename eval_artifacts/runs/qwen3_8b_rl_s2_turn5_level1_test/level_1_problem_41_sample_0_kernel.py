import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1D Max Pooling
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(const float* input, float* output, 
                                int N, int C, int L, 
                                int kernel_size, int stride, 
                                int padding, int dilation,
                                int L_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * L_out) return;

    int n = idx / (C * L_out);
    int rem = idx % (C * L_out);
    int c = rem / L_out;
    int l_out = rem % L_out;

    int l_start = l_out * stride - padding;
    int l_end = l_start + kernel_size * dilation;

    float max_val = -INFINITY;
    for (int i = l_start; i < l_end; i += dilation) {
        if (i >= 0 && i < L) {
            int input_idx = n * C * L + c * L + i;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }
    output[idx] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int L = input.size(2);
    int L_out = (L + 2*padding - dilation*kernel_size) / stride + 1;
    
    torch::Tensor output = torch::empty({N, C, L_out}, input.options());
    
    int total_elements = N * C * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    maxpool1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, L,
        kernel_size, stride,
        padding, dilation,
        L_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool1d = load_inline(
    name='maxpool1d',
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
        return maxpool1d.maxpool1d_cuda(x, self.kernel_size, self.stride, self.padding, self.dilation)