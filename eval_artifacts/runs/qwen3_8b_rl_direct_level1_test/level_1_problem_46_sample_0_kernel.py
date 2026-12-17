import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused 3D average pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * (input_depth - kernel_size + 2 * padding) / stride * (input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / ((input_depth - kernel_size + 2 * padding) / stride * (input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride);
    int remaining = idx % ((input_depth - kernel_size + 2 * padding) / stride * (input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride);
    int d_out = remaining / ((input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride);
    remaining %= ((input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride);
    int h_out = remaining / ((input_width - kernel_size + 2 * padding) / stride);
    int w_out = remaining % ((input_width - kernel_size + 2 * padding) / stride);

    // Calculate input window start indices
    int d_start = d_out * stride + padding;
    int h_start = h_out * stride + padding;
    int w_start = w_out * stride + padding;

    // Sum the window values
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int d = d_start + kd;
                int h = h_start + kh;
                int w = w_start + kw;
                if (d < input_depth && h < input_height && w < input_width) {
                    int input_idx = n * channels * input_depth * input_height * input_width +
                                    (d * input_height * input_width + h * input_width + w) * channels +
                                    (channels * input_depth * input_height * input_width * batch_size) * n;
                    sum += input[input_idx];
                }
            }
        }
    }

    // Write output
    int output_idx = n * channels * (input_depth - kernel_size + 2 * padding) / stride * (input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride +
                    (d_out * (input_height - kernel_size + 2 * padding) / stride * (input_width - kernel_size + 2 * padding) / stride) +
                    h_out * (input_width - kernel_size + 2 * padding) / stride +
                    w_out;
    output[output_idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor avg_pool3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (batch, channels, depth, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - kernel_size + 2 * padding) / stride + 1;
    int output_height = (input_height - kernel_size + 2 * padding) / stride + 1;
    int output_width = (input_width - kernel_size + 2 * padding) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        channels,
        input_depth,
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
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool3d = load_inline(
    name='avg_pool3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.avg_pool.kernel_size
        stride = self.avg_pool.stride if self.avg_pool.stride is not None else kernel_size
        padding = self.avg_pool.padding
        return avg_pool3d.avg_pool3d_cuda(x, kernel_size, stride, padding)