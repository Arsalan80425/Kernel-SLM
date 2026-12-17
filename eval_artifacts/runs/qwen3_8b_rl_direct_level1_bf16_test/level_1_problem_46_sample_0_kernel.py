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
    int total_elements = batch_size * channels * ((input_depth + 2 * padding - kernel_size) / stride + 1) *
                         ((input_height + 2 * padding - kernel_size) / stride + 1) *
                         ((input_width + 2 * padding - kernel_size) / stride + 1);
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / ((input_depth + 2 * padding - kernel_size) / stride + 1) /
             ((input_height + 2 * padding - kernel_size) / stride + 1) /
             ((input_width + 2 * padding - kernel_size) / stride + 1);
    int c = (idx / ((input_depth + 2 * padding - kernel_size) / stride + 1) /
             ((input_height + 2 * padding - kernel_size) / stride + 1)) % channels;
    int d_out = (idx / ((input_depth + 2 * padding - kernel_size) / stride + 1)) % 
                ((input_depth + 2 * padding - kernel_size) / stride + 1);
    int h_out = (idx / ((input_depth + 2 * padding - kernel_size) / stride + 1) / 
                ((input_height + 2 * padding - kernel_size) / stride + 1)) % 
                ((input_height + 2 * padding - kernel_size) / stride + 1);
    int w_out = idx % ((input_width + 2 * padding - kernel_size) / stride + 1);

    // Calculate input window start indices
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Sum the window elements
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d = d_start + kd;
        if (d < 0 || d >= input_depth) continue;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h = h_start + kh;
            if (h < 0 || h >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w = w_start + kw;
                if (w < 0 || w >= input_width) continue;
                int input_idx = n * channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                d * input_height * input_width +
                                h * input_width +
                                w;
                sum += input[input_idx];
            }
        }
    }

    // Compute average and write output
    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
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

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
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