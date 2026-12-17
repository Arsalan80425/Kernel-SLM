import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool1d_kernel(const float* input, float* output, 
                                  int batch_size, int in_channels, 
                                  int input_length, int kernel_size, 
                                  int stride, int padding, 
                                  int output_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * in_channels * output_length) return;

    int b = idx / (in_channels * output_length);
    int remainder = idx % (in_channels * output_length);
    int c = remainder / output_length;
    int ol = remainder % output_length;

    int start = ol * stride - padding;
    float sum = 0.0f;

    for(int i=0; i<kernel_size; ++i) {
        int pos = start + i;
        if(pos >=0 && pos < input_length) {
            sum += input[b * in_channels * input_length + c * input_length + pos];
        }
    }

    output[idx] = sum / kernel_size;
}

torch::Tensor avg_pool1d_cuda(torch::Tensor input, int kernel_size, 
                              int stride, int padding) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int output_length = (input_length + 2*padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({batch_size, in_channels, output_length}, input.options());
    int total_elements = batch_size * in_channels * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size -1) / block_size;
    
    avg_pool1d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels,
        input_length, kernel_size,
        stride, padding,
        output_length
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool1d_cuda(torch::Tensor input, int kernel_size, 
                              int stride, int padding);
"""

# Compile and load CUDA extension
avg_pool_cuda = load_inline(
    name='avg_pool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, 
                                    stride=stride, 
                                    padding=padding)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool_cuda.avg_pool1d_cuda(x, 
                                            self.avg_pool.kernel_size[0], 
                                            self.avg_pool.stride[0], 
                                            self.avg_pool.padding[0])