import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused MaxPool2d
source = """
#include <torch/extension.h>

__global__ void maxpool2d_kernel(const float* input, float* output, 
                                int input_h, int input_w, 
                                int output_h, int output_w,
                                int kernel_size, int stride, 
                                int padding, int dilation) {
    const int batch = blockIdx.x / output_w;
    const int channel = blockIdx.x % output_w;
    const int output_idx = batch * output_w + channel;
    
    const int start_h = (blockIdx.y - padding) * stride;
    const int start_w = (blockIdx.z - padding) * stride;
    
    float max_val = -INFINITY;
    for (int h = 0; h < kernel_size; ++h) {
        const int input_h_start = start_h + h * dilation;
        for (int w = 0; w < kernel_size; ++w) {
            const int input_w_start = start_w + w * dilation;
            if (input_h_start >= 0 && input_h_start < input_h && 
                input_w_start >= 0 && input_w_start < input_w) {
                const int input_idx = input_h_start * input_w + input_w_start;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[output_idx] = max_val;
}

torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation) {
    const int batch = input.size(0);
    const int channels = input.size(1);
    const int input_h = input.size(2);
    const int input_w = input.size(3);
    
    const int output_h = (input_h + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    const int output_w = (input_w + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({batch, channels, output_h, output_w}, input.options());
    
    const dim3 grid(batch * output_w, output_h, output_w);
    const dim3 block(256);
    
    maxpool2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_h, input_w,
        output_h, output_w,
        kernel_size, stride,
        padding, dilation
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor maxpool2d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool_cuda = load_inline(
    name='maxpool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool_cuda.maxpool2d_cuda(x, 
                                          self.maxpool.kernel_size[0], 
                                          self.maxpool.stride[0], 
                                          self.maxpool.padding[0], 
                                          self.maxpool.dilation[0])