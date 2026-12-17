import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for Conv2d + min + tanh + tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_tanh_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                          int N, int C, int H, int W, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * H * W) return;

    int b = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Compute convolution
    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        for (int i = 0; i < K; ++i) {
            int input_h = h + i;
            int input_w = w + i;
            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                sum += input[b * C * H * W + c * H * W + input_h * W + input_w] * weight[c * K + i];
            }
        }
    }
    sum += bias[0];  // Assuming single bias element for simplicity

    // Apply min and tanh
    float min_val = sum;
    for (int c = 1; c < C; ++c) {
        sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            int input_h = h + i;
            int input_w = w + i;
            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                sum += input[b * C * H * W + c * H * W + input_h * W + input_w] * weight[c * K + i];
            }
        }
        sum += bias[0];
        min_val = fminf(min_val, sum);
    }

    output[idx] = tanhf(min_val);
}

torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int K = weight.size(0);

    auto output = torch::empty({N, 1, H, W}, input.options());
    int total_elements = N * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_min_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W, K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_min_tanh_cuda(x, self.conv.weight, self.conv.bias)