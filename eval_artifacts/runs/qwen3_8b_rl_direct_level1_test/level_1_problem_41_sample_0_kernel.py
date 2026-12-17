import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused MaxPool1d
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int input_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels) return;

    int b = idx / channels;
    int c = idx % channels;

    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;
    for (int i = 0; i < output_length; ++i) {
        int start = i * stride - padding;
        int end = start + dilation * (kernel_size - 1) + kernel_size;
        float max_val = -INFINITY;
        for (int j = start; j < end && j < input_length; ++j) {
            max_val = fmaxf(max_val, input[b * channels * input_length + c * input_length + j]);
        }
        output[b * channels * output_length + c * output_length + i] = max_val;
    }
}

torch::Tensor maxpool1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_length = input.size(2);
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_length}, input.options());
    int total_elements = batch_size * channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    maxpool1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        input_length,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool1d_extension = load_inline(
    name='maxpool1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool1d_cuda'],
    verbose=True,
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
        return maxpool1d_extension.maxpool1d_cuda(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation
        )