import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused bias subtraction and tanh activation
source = """
#include <torch/extension.h>

__global__ void fused_bias_tanh_kernel(const float* input, const float* bias, float* output, int num_elements, int bias_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const int b_idx = idx % bias_size;
        float val = input[idx] - bias[b_idx];
        output[idx] = tanhf(val);
    }
}

torch::Tensor fused_bias_tanh_cuda(torch::Tensor input, torch::Tensor bias) {
    const int num_elements = input.numel();
    const int bias_size = bias.size(0);
    
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_bias_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        bias_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_bias_tanh_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bias_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, 
                                                stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_bias_tanh_cuda(x, self.bias)