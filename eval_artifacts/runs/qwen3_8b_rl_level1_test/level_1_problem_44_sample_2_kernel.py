import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 1D Average Pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool_kernel(const float* input, float* output, int batch_size, int in_channels, int input_length, int kernel_size, int stride, int padding) {
    int n = blockIdx.x / in_channels;
    int c = blockIdx.x % in_channels;
    int output_length = (input_length + 2 * padding - kernel_size) / stride + 1;
    int output_idx = blockIdx.y * blockDim.x + threadIdx.x;

    if (n >= batch_size || c >= in_channels || output_idx >= output_length) return;

    int start = output_idx * stride - padding;
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int input_pos = start + i;
        if (input_pos >= 0 && input_pos < input_length) {
            sum += input[n * in_channels * input_length + c * input_length + input_pos];
        }
    }
    output[n * in_channels * output_length + c * output_length + output_idx] = sum / kernel_size;
}

torch::Tensor avg_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int output_length = (input_length + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, in_channels, output_length}, input.options());
    int grid_size = batch_size * in_channels;
    int block_size = 256;
    avg_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        input_length,
        kernel_size,
        stride,
        padding
    );
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool_extension = load_inline(
    name='avg_pool_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool_extension.avg_pool_cuda(x, self.avg_pool.kernel_size[0], self.avg_pool.stride[0], self.avg_pool.padding[0])