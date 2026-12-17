import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, 
                                 int batch_size, int channels, int H, int W, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_positions = batch_size * channels * H * W;
    if (idx >= total_positions) return;

    int batch = idx / (channels * H * W);
    int rem = idx % (channels * H * W);
    int channel = rem / (H * W);
    rem %= (H * W);
    int h = rem / W;
    int w = rem % W;

    int input_offset = batch * channels * H * W + channel * H * W + h * W + w;
    float val = input[input_offset];

    val = (val + bias[channel]) * 10.0f;
    output[idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int kernel_size = input.size(2);  // Assuming kernel_size matches input's spatial dimensions

    auto output = torch::empty({batch_size, channels, 1, 1}, input.options());
    int total_positions = batch_size * channels * H * W;
    const int block_size = 256;
    int grid_size = (total_positions + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        channels,
        H,
        W,
        kernel_size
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
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.bias)