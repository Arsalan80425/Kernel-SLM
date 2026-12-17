import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Max Pooling 2D
source = """
#include <torch/extension.h>

__global__ void max_pool2d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * ((input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1) * ((input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1);
    if (index >= total_elements) return;

    // Calculate output indices
    int n = index / ((input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1) / ((input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1);
    int c = (index / ((input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)) % channels;
    int h_out = (index / ((input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1)) % ((input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1);
    int w_out = index % ((input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1);

    // Calculate input window start positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Find max in window
    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_start + i * dilation;
            int w_in = w_start + j * dilation;
            if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                int input_idx = n * channels * input_height * input_width + c * input_height * input_width + h_in * input_width + w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Write output
    int output_idx = n * channels * ((input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1) * ((input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1) + 
                  c * ((input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1) + h_out * ((input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1) + w_out;
    output[output_idx] = max_val;
}

torch::Tensor max_pool2d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_height = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_height, output_width}, input.options());

    int total_elements = batch_size * channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
max_pool2d_extension = load_inline(
    name='max_pool2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_pool2d_extension.max_pool2d_cuda(
            x,
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.maxpool.padding[0],
            self.maxpool.dilation[0]
        )