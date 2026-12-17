import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused conv + activation CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_relu_hardswish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H, int W, int kernel_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    
    if (idx >= total_elements) return;

    // Calculate 4D indices
    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    // Calculate sum for convolution
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int h_in = h + k;
        if (h_in < 0 || h_in >= H) continue;
        float val = input[n * C * H * W + c * H * W + h_in * W + w];
        sum += val;
    }
    
    // Apply ReLU and HardSwish
    float x = fmaxf(0.0f, sum);
    float hardswish = x * fminf(fmaxf((x + 3.0f) / 6.0f, 0.0f), 1.0f);
    
    // Write to output
    output[idx] = hardswish;
}

torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
    int kernel_size) {

    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    auto output = torch::empty_like(input);
    int total_elements = N * C * H * W;
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_relu_hardswish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, kernel_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_relu_hardswish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
    int kernel_size);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_relu_hardswish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_relu_hardswish_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias, 
            self.conv.kernel_size[0]
        )