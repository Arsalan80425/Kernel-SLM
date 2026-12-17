import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D average pooling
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
    int kernel_d, 
    int kernel_h, 
    int kernel_w,
    int stride_d, 
    int stride_h, 
    int stride_w,
    int padding_d, 
    int padding_h, 
    int padding_w,
    int output_depth, 
    int output_height, 
    int output_width
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * channels * output_depth * output_height * output_width) {
        return;
    }

    // Decompose index into output dimensions
    int n = index / (channels * output_depth * output_height * output_width);
    int remainder = index % (channels * output_depth * output_height * output_width);
    int c = remainder / (output_depth * output_height * output_width);
    remainder = remainder % (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder = remainder % (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    // Compute input window start indices
    int start_d = d * stride_d - padding_d;
    int start_h = h * stride_h - padding_h;
    int start_w = w * stride_w - padding_w;

    // Check if window is within bounds
    bool valid = true;
    for (int i = 0; i < kernel_d; ++i) {
        if (start_d + i < 0 || start_d + i >= input_depth) valid = false;
    }
    for (int i = 0; i < kernel_h; ++i) {
        if (start_h + i < 0 || start_h + i >= input_height) valid = false;
    }
    for (int i = 0; i < kernel_w; ++i) {
        if (start_w + i < 0 || start_w + i >= input_width) valid = false;
    }

    // Compute sum of valid window elements
    float sum = 0.0f;
    for (int i = 0; i < kernel_d; ++i) {
        if (start_d + i < 0 || start_d + i >= input_depth) break;
        for (int j = 0; j < kernel_h; ++j) {
            if (start_h + j < 0 || start_h + j >= input_height) break;
            for (int k = 0; k < kernel_w; ++k) {
                if (start_w + k < 0 || start_w + k >= input_width) break;
                sum += input[((n * channels + c) * input_depth + (start_d + i)) * input_height * input_width + 
                            ((start_h + j) * input_width + (start_w + k))];
            }
        }
    }

    // Write result if window is valid
    if (valid) {
        output[index] = sum / (kernel_d * kernel_h * kernel_w);
    }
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

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;

    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    // Calculate output dimensions
    int output_depth = (input_depth + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, channels, input_depth, input_height, input_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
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