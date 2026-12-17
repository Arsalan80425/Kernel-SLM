import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused MaxPool1d
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(const float* input, float* output, int kernel_size, int stride, int padding, int dilation, int input_length, int output_length, int channels, int batch_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * channels * output_length) return;

    int batch = index / (channels * output_length);
    int remainder = index % (channels * output_length);
    int channel = remainder / output_length;
    int out_pos = remainder % output_length;

    int start = batch * channels * input_length + channel * input_length + out_pos * stride;
    float max_val = -INFINITY;

    for (int i = 0; i < kernel_size; ++i) {
        int input_idx = start + i * dilation;
        if (input_idx >= batch * channels * input_length + channel * input_length) break;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    output[index] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_length = input.size(2);
    
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    
    auto output = torch::empty({batch_size, channels, output_length}, input.options());
    
    int num_elements = batch_size * channels * output_length;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    maxpool1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        dilation,
        input_length,
        output_length,
        channels,
        batch_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load CUDA extension
maxpool_cuda = load_inline(
    name='maxpool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, return_indices=return_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.maxpool.kernel_size
        stride = self.maxpool.stride
        padding = self.maxpool.padding
        dilation = self.maxpool.dilation
        return maxpool_cuda.maxpool1d_cuda(x, kernel_size, stride, padding, dilation)