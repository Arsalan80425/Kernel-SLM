import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused average pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(const float* input, float* output, 
                                  int batch_size, int channels, 
                                  int input_h, int input_w,
                                  int kernel_size, int stride, int padding,
                                  int output_h, int output_w) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * output_h * output_w;
    if (index >= total_elements) return;

    // Calculate 4D indices
    int b = index / (channels * output_h * output_w);
    int remainder = index % (channels * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    // Calculate input window start indices
    int ih_start = oh * stride - padding;
    int iw_start = ow * stride - padding;

    // Sum the window elements
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int ih = ih_start + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int iw = iw_start + kw;
            if (ih >= 0 && ih < input_h && iw >= 0 && iw < input_w) {
                int input_idx = b * channels * input_h * input_w + 
                               c * input_h * input_w + 
                               ih * input_w + iw;
                sum += input[input_idx];
            }
        }
    }

    // Write output
    int output_idx = b * channels * output_h * output_w + 
                   c * output_h * output_w + 
                   oh * output_w + ow;
    output[output_idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, 
                              int stride, int padding) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    // Calculate output dimensions
    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, channels, output_h, output_w}, 
                              input.options());

    // Launch kernel
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        input_h,
        input_w,
        kernel_size,
        stride,
        padding,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, 
                              int stride, int padding);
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
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, 
                                     stride=stride, 
                                     padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get parameters from submodule
        k = self.avg_pool.kernel_size
        s = self.avg_pool.stride if self.avg_pool.stride is not None else k
        p = self.avg_pool.padding
        
        return avg_pool_cuda.avg_pool2d_cuda(x, k, s, p)