import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for 2D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(const float* input, float* output, int kernel_size, int stride, int padding, 
                                  int batch_size, int channels, int input_h, int input_w, int output_h, int output_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_h * output_w) return;

    int n = idx / (channels * output_h * output_w);
    int remaining = idx % (channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining = remaining % (output_h * output_w);
    int i = remaining / output_w;
    int j = remaining % output_w;

    int start_h = i * stride - padding;
    int start_w = j * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h = start_h + kh;
            int w = start_w + kw;
            if (h >= 0 && h < input_h && w >= 0 && w < input_w) {
                int input_idx = n * channels * input_h * input_w + c * input_h * input_w + h * input_w + w;
                sum += input[input_idx];
            }
        }
    }
    output[idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_h, output_w}, input.options());
    
    int total_elements = batch_size * channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        batch_size,
        channels,
        input_h,
        input_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool2d_ext = load_inline(
    name='avg_pool2d_ext',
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
        return avg_pool2d_ext.avg_pool2d_cuda(x, self.avg_pool.kernel_size, self.avg_pool.stride, self.avg_pool.padding)