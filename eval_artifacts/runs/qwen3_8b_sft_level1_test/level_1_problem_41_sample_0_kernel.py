import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused MaxPool1d
source = """
#include <torch/extension.h>

__global__ void maxpool1d_kernel(const float* input, float* output, 
                                int kernel_size, int stride, int padding, 
                                int dilation, int batch_size, int channels, 
                                int input_length, int output_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * output_length) return;

    // Calculate 3D indices
    int n = idx / (channels * output_length);
    int c = (idx / output_length) % channels;
    int ol = idx % output_length;

    int start = ol * stride - padding;
    float max_val = -INFINITY;

    // Process kernel window with dilation
    for (int k = 0; k < kernel_size; ++k) {
        int pos = start + k * dilation;
        if (pos >= 0 && pos < input_length) {
            int input_idx = n * channels * input_length + c * input_length + pos;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    output[idx] = max_val;
}

torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_length = input.size(2);
    
    int output_length = (input_length + 2*padding - dilation*(kernel_size-1) -1)/stride +1;
    auto output = torch::empty({batch_size, channels, output_length}, input.options());

    dim3 block(256);
    dim3 grid((batch_size * channels * output_length + 255) / 256);

    maxpool1d_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        kernel_size, stride, padding, dilation,
        batch_size, channels, input_length, output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor maxpool1d_cuda(torch::Tensor input, int kernel_size, 
                             int stride, int padding, int dilation);
"""

# Load the CUDA extension
maxpool_cuda = load_inline(
    name='maxpool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['maxpool1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return maxpool_cuda.maxpool1d_cuda(
            x, self.kernel_size, self.stride, self.padding, self.dilation
        )