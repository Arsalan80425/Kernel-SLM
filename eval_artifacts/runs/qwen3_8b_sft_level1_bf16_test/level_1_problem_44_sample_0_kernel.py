import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool1d_kernel(const float* input, float* output, int input_length, int kernel_size, int stride, int padding, int channels, int batch_size, int output_length) {
    int batch_idx = blockIdx.x;
    int channels_idx = blockIdx.y;
    int input_pos = batch_idx * channels * input_length + channels_idx * input_length;
    int output_pos = batch_idx * channels * output_length + channels_idx * output_length;
    int input_start = input_pos + padding;

    for (int i = threadIdx.x; i < output_length; i += blockDim.x) {
        int input_end = input_start + kernel_size;
        if (input_end > input_length) input_end = input_length;
        float sum = 0.0f;
        for (int j = input_start; j < input_end; ++j) {
            sum += input[input_pos + j];
        }
        output[output_pos + i] = sum / kernel_size;
        input_start += stride;
    }
}

torch::Tensor avg_pool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_length = input.size(2);
    int output_length = (input_length + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, channels, output_length}, input.options());
    
    int num_blocks = batch_size * channels;
    int threads_per_block = 256;
    
    avg_pool1d_kernel<<<num_blocks, threads_per_block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_length,
        kernel_size,
        stride,
        padding,
        channels,
        batch_size,
        output_length
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
avg_pool1d_cuda = load_inline(
    name='avg_pool1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool1d_cuda.avg_pool1d_cuda(x, self.avg_pool.kernel_size, self.avg_pool.stride, self.avg_pool.padding)