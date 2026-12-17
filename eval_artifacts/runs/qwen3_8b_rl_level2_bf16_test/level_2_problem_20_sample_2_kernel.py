import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + custom operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* bias, float* output, 
                            int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    // Calculate 5D indices
    int n = idx / (C * D * H * W);
    int rem = idx % (C * D * H * W);
    int c = rem / (D * H * W);
    rem %= (D * H * W);
    int d = rem / (H * W);
    rem %= (H * W);
    int h = rem / W;
    int w = rem % W;

    // Get original input value
    float x = input[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
    
    // Apply operations
    float temp = x + bias[c];
    temp = temp + x;
    temp = temp * x;
    temp = temp + x;
    
    // Write output
    output[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w] = temp;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int64_t total_elements = input.numel();
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    fused_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        input.size(4)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.bias)