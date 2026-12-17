import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 1D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool1d_kernel(const float* input, float* output, int batch_size, int channels, int input_length, int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_length) return;

    int batch = idx / (channels * output_length);
    int remaining = idx % (channels * output_length);
    int channel = remaining / output_length;
    int output_idx = remaining % output_length;

    int input_start = output_idx * stride - padding;
    int input_end = input_start + kernel_size;

    float sum = 0.0f;
    for (int i = input_start; i < input_end; ++i) {
        if (i >= 0 && i < input_length) {
            sum += input[batch * channels * input_length + channel * input_length + i];
        }
    }
    output[idx] = sum / kernel_size;
}

torch::Tensor avg_pool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_length = input.size(2);
    int output_length = (input_length + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_length}, input.options());
    int total_elements = batch_size * channels * output_length;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        input_length,
        kernel_size,
        stride,
        padding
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
        return avg_pool1d_cuda.avg_pool1d_cuda(x, self.avg_pool.kernel_size[0], self.avg_pool.stride[0], self.avg_pool.padding[0])