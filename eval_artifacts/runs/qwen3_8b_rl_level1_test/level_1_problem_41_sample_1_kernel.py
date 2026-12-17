import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1D Max Pooling
source = """
#include <torch/extension.h>

__global__ void max_pool_1d_kernel(const float* input, float* output, int batch_size, int num_features, int input_length, int kernel_size, int stride, int padding, int dilation, int output_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_features * output_length) return;

    int n = idx / (num_features * output_length);
    int remaining = idx % (num_features * output_length);
    int f = remaining / output_length;
    int l = remaining % output_length;

    int start = l * stride - padding;
    int end = start + kernel_size * dilation;

    float max_val = -INFINITY;
    for (int i = start; i < end; i += dilation) {
        if (i < 0 || i >= input_length) continue;
        int input_idx = n * num_features * input_length + f * input_length + i;
        max_val = fmaxf(max_val, input[input_idx]);
    }
    output[idx] = max_val;
}

torch::Tensor max_pool_1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D (batch_size, num_features, input_length)");
    int batch_size = input.size(0);
    int num_features = input.size(1);
    int input_length = input.size(2);
    
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    
    torch::Tensor output = torch::empty({batch_size, num_features, output_length}, input.options());
    
    int total_elements = batch_size * num_features * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    max_pool_1d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        num_features,
        input_length,
        kernel_size,
        stride,
        padding,
        dilation,
        output_length
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor max_pool_1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
max_pool_cuda = load_inline(
    name='max_pool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool_1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stride = self.maxpool.stride
        padding = self.maxpool.padding
        dilation = self.maxpool.dilation
        return max_pool_cuda.max_pool_1d_cuda(x, self.maxpool.kernel_size, stride, padding, dilation)