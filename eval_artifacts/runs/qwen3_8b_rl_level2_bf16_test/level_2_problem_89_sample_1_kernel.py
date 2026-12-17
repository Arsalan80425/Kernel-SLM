import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* subtract,
    float* output,
    int N, int C, int D_out, int H_out, int W_out
) {
    const int b = blockIdx.x;
    const int idx = threadIdx.x;
    const int total_positions = D_out * H_out * W_out;
    
    if (b >= N || idx >= total_positions) return;
    
    const int d = idx / (H_out * W_out);
    const int remainder = idx % (H_out * W_out);
    const int h = remainder / W_out;
    const int w = remainder % W_out;

    const int input_idx = b * C * D_out * H_out * W_out + 
                         d * H_out * W_out + 
                         h * W_out + 
                         w;

    float val = input[input_idx];
    val = val - subtract[d];  // Element-wise subtraction
    val = val * (1.0f + tanhf(val)) * 0.5f;  // Swish activation
    output[b * D_out * H_out * W_out + d * H_out * W_out + h * W_out + w] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D_out = input.size(2);
    const int H_out = input.size(3);
    const int W_out = input.size(4);

    auto output = torch::empty({N, D_out, H_out, W_out}, input.options());
    
    const int block_size = 256;
    const int grid_size = N;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        subtract.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_out, H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))  # Maintain parameter for state_dict

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        x = fused_ops.fused_ops_cuda(x, self.subtract)
        return x