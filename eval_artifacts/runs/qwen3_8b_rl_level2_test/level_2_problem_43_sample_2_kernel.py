import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused LogSumExp + ReLU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void logsumexp_relu_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float max_val = -INFINITY;
        for (int i = 0; i < 128; ++i) {
            int element_idx = idx * 128 + i;
            if (element_idx < num_elements) {
                max_val = fmaxf(max_val, input[element_idx]);
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < 128; ++i) {
            int element_idx = idx * 128 + i;
            if (element_idx < num_elements) {
                sum += expf(input[element_idx] - max_val);
            }
        }
        float result = logf(sum) + max_val;
        output[idx] = fmaxf(result, 0.0f);
    }
}

torch::Tensor logsumexp_relu_cuda(torch::Tensor input) {
    int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    logsumexp_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor logsumexp_relu_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
logsumexp_relu = load_inline(
    name='logsumexp_relu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['logsumexp_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.max_pool(x)
        x = logsumexp_relu.logsumexp_relu_cuda(x)
        return x