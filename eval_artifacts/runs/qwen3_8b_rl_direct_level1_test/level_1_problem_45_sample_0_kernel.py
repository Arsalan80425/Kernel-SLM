import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused average pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * (input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride;
    if (index >= total_elements) return;

    // Calculate output indices
    int n = index / ((input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride);
    int remaining = index % ((input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride);
    int h_out = remaining / ((input_width - kernel_size + 2 * padding) / stride);
    int w_out = remaining % ((input_width - kernel_size + 2 * padding) / stride);

    // Calculate input window start indices
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Sum the window values
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_start + i;
            int w_in = w_start + j;
            if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                int input_idx = n * channels * input_height * input_width + 
                                channels * h_in * input_width + w_in;
                sum += input[input_idx];
            }
        }
    }

    // Write the average to output
    int output_idx = n * channels * ((input_height - kernel_size + 2 * padding) / stride) * ((input_width - kernel_size + 2 * padding) / stride) +
                     channels * h_out * ((input_width - kernel_size + 2 * padding) / stride) + w_out;
    output[output_idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool2d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_height = (input_height - kernel_size + 2 * padding) / stride + 1;
    int output_width = (input_width - kernel_size + 2 * padding) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_height, output_width}, input.options());

    int total_elements = batch_size * channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool2d_cuda = load_inline(
    name='avg_pool2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.avg_pool.kernel_size
        stride = self.avg_pool.stride
        padding = self.avg_pool.padding
        return avg_pool2d_cuda.avg_pool2d_cuda(x, kernel_size, stride, padding)