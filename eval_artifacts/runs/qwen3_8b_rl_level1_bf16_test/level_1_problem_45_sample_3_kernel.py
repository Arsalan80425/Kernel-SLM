import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(const float* input, float* output, 
                                 int kernel_size, int stride_h, int stride_w,
                                 int input_h, int input_w, int output_h, int output_w,
                                 int channels, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / (channels * output_h * output_w);
    int remaining = idx % (channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int i = remaining / output_w;
    int j = remaining % output_w;

    int start_h = i * stride_h;
    int end_h = start_h + kernel_size;
    int start_w = j * stride_w;
    int end_w = start_w + kernel_size;

    float sum = 0.0f;
    for (int h = start_h; h < end_h && h < input_h; ++h) {
        for (int w = start_w; w < end_w && w < input_w; ++w) {
            int input_idx = n * channels * input_h * input_w + c * input_h * input_w + h * input_w + w;
            sum += input[input_idx];
        }
    }
    output[idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride_h, int stride_w) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_h = (input_h - kernel_size) / stride_h + 1;
    int output_w = (input_w - kernel_size) / stride_w + 1;

    auto output = torch::empty({batch_size, channels, output_h, output_w}, input.options());
    int num_elements = output.numel();

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        stride_h,
        stride_w,
        input_h,
        input_w,
        output_h,
        output_w,
        channels,
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride_h, int stride_w);
"""

# Load the CUDA extension
avg_pool_cuda = load_inline(
    name='avg_pool_cuda',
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
        kernel_size = self.avg_pool.kernel_size[0]
        stride_h = self.avg_pool.stride[0]
        stride_w = self.avg_pool.stride[1]
        return avg_pool_cuda.avg_pool2d_cuda(x, kernel_size, stride_h, stride_w)