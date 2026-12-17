import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MaxPool1d
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(const float* input, float* output, 
                                 int kernel_size, int stride, 
                                 int padding, int dilation,
                                 int L, int kernel_size_dilated,
                                 int output_L, int batch_size, int features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_idx = idx;
    
    if (output_idx >= batch_size * features * output_L) return;
    
    // Decompose output index into batch, feature, and spatial dimensions
    int b = output_idx / (features * output_L);
    int f = (output_idx / output_L) % features;
    int l_out = output_idx % output_L;
    
    // Calculate input window start and end positions
    int l_in_start = l_out * stride - padding;
    int l_in_end = l_in_start + kernel_size_dilated;
    
    // Clamp window within valid input range
    l_in_start = max(0, l_in_start);
    l_in_end = min(L, l_in_end);
    
    // If window is invalid, output is -inf
    if (l_in_end <= l_in_start) {
        output[output_idx] = -INFINITY;
        return;
    }
    
    // Find max in window
    float max_val = -INFINITY;
    for(int l_in = l_in_start; l_in < l_in_end; ++l_in) {
        int input_idx = b * features * L + f * L + l_in;
        max_val = fmaxf(max_val, input[input_idx]);
    }
    
    output[output_idx] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, 
                            int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D (batch, features, L)");
    
    int B = input.size(0);
    int C = input.size(1);
    int L = input.size(2);
    
    int kernel_size_dilated = dilation * (kernel_size - 1) + 1;
    int output_L = (L + 2 * padding - kernel_size_dilated) / stride + 1;
    
    auto output = torch::empty({B, C, output_L}, input.options());
    
    const int block_size = 256;
    int num_blocks = (B * C * output_L + block_size - 1) / block_size;
    
    maxpool1d_kernel<<<num_blocks, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        dilation,
        L,
        kernel_size_dilated,
        output_L,
        B,
        C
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
        return maxpool1d.maxpool1d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation
        )