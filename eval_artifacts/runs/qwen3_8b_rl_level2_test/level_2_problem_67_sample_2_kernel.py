import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused GELU + AdaptiveAvgPool2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_gelu_adaptive_avg_pool2d_kernel(const float* input, float* output, int B, int C, int H, int W, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch = idx / C;
    int channel = idx % C;
    
    if (batch >= B || channel >= C) return;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = (batch * C + channel) * H * W + i * W + j;
            sum += input[input_h];
        }
    }

    float mean = sum / (kernel_size * kernel_size);
    output[idx] = 0.5f * mean * (1.0f + tanhf(0.7978845608f * (mean + 0.044715f * mean * mean * mean)));
}

torch::Tensor fused_gelu_adaptive_avg_pool2d_cuda(torch::Tensor input, int kernel_size) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    auto output = torch::empty({B, C}, input.options());
    int num_elements = B * C;
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_gelu_adaptive_avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W, kernel_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_adaptive_avg_pool2d_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_adaptive_avg_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_gelu_adaptive_avg_pool2d_cuda(self.conv(x), self.conv.kernel_size[0])