import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* sum_tensor, float* output, 
                            int num_elements, int out_channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Apply LeakyReLU
    float x = input[idx];
    x = fmaxf(x * 0.2f, x);

    // Add sum_tensor (channel-wise)
    x += sum_tensor[idx / out_channels];

    // Clamp
    x = fminf(fmaxf(x, -1.0f), 1.0f);

    // GELU (tanh approximation)
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));

    output[idx] = gelu;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int out_channels = sum_tensor.size(0);
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_tensor.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        out_channels
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(self.conv(x), self.sum_tensor)