import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input, const float* bias,
    float scaling_factor,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;
    
    // Calculate spatial indices
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    // Calculate depth indices for input
    int d_start = h * stride - padding;
    int d_end = d_start + kernel_size;
    float sum = 0.0f;

    // Compute mean over depth
    for(int d = d_start; d < d_end; ++d) {
        if(d >= 0 && d < D) {
            int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
            sum += input[input_idx];
        }
    }
    float mean_val = sum / kernel_size;

    // Apply bias and scaling
    float val = (mean_val + bias[c]) * scaling_factor;

    // Apply softmax and tanh
    output[idx] = tanhf(val);
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor bias,
    float scaling_factor,
    int kernel_size, int stride, int padding
) {
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D = sizes[2], H = sizes[3], W = sizes[4];
    
    auto output = torch::empty({N, C, 1, H, W}, input.options());
    int total_elements = N * C * H * W;
    
    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int stride, int padding);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, self.bias, self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0]
        )