import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MaxPool1d
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(const float* input, float* output, 
                                 int N, int C, int L_in, int L_out,
                                 int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * L_out;
    if (idx >= total_elements) return;

    // Decompose index into batch, channel, output position
    int n = idx / (C * L_out);
    int remainder = idx % (C * L_out);
    int c = remainder / L_out;
    int l_out = remainder % L_out;

    // Calculate input window start
    int l_in_start = l_out * stride - padding;
    int end = l_in_start + kernel_size * dilation;

    float max_val = -INFINITY;
    for (int i = l_in_start; i < end; i += dilation) {
        int l_in = i;
        if (l_in < 0 || l_in >= L_in) continue;
        int input_idx = n * C * L_in + c * L_in + l_in;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    output[idx] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D (batch, channels, sequence)");
    int N = input.size(0);
    int C = input.size(1);
    int L_in = input.size(2);
    int L_out = (L_in + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1;

    auto output = torch::empty({N, C, L_out}, input.options());
    
    int total_elements = N * C * L_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool1d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, L_in, L_out,
        kernel_size, stride, padding, dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool1d_cuda = load_inline(
    name='maxpool1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        # Preserve original submodule for state dict compatibility
        self.maxpool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract parameters from submodule
        kernel_size = self.maxpool.kernel_size
        stride = self.maxpool.stride
        padding = self.maxpool.padding
        dilation = self.maxpool.dilation
        
        # Bypass original submodule and use fused kernel
        return maxpool1d_cuda.maxpool1d_cuda(
            x, 
            kernel_size, 
            stride, 
            padding, 
            dilation
        )