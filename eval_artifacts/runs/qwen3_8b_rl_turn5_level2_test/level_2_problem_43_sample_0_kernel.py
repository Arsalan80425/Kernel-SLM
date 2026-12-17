import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused logsumexp and ReLU CUDA kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void logsumexp_relu_kernel(const float* input, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    // Process multiple elements using grid-stride loop
    for (int i = idx; i < num_elements; i += blockDim.x * gridDim.x) {
        max_val = fmaxf(max_val, input[i]);
        sum_exp += expf(input[i] - max_val);
    }

    float log_sum = logf(sum_exp);
    output[idx] = fmaxf(log_sum, 0.0f);
}

torch::Tensor logsumexp_relu_cuda(torch::Tensor input) {
    torch::Tensor output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    logsumexp_relu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor logsumexp_relu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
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
        x = fused_ops.logsumexp_relu_cuda(x)
        return x