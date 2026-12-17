import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for min, sum, GELU, and add
source = """
#include <torch/extension.h>

__global__ void fused_min_sum_gelu_add_kernel(const float *input, const float *bias, float *output, 
                                             int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * W;
    if (idx >= total_elements) return;

    int b = idx / W;
    int w = idx % W;

    float min_val = INFINITY;
    for (int c = 0; c < C; ++c) {
        float min_h = INFINITY;
        for (int h = 0; h < H; ++h) {
            int input_idx = b * C * H * W + c * H * W + h * W + w;
            min_h = fminf(min_h, input[input_idx]);
        }
        min_val = fminf(min_val, min_h);
    }

    float sum_h = 0.0f;
    for (int h = 0; h < H; ++h) {
        int input_idx = b * C * H * W + 0 * H * W + h * W + w;
        sum_h += input[input_idx];
    }

    float gelu = 0.5f * sum_h * (1.0f + tanhf(0.7978845608f * (sum_h + 0.044715f * sum_h * sum_h * sum_h)));

    int output_idx = b * W + w;
    output[output_idx] = gelu + bias[0];
}

torch::Tensor fused_min_sum_gelu_add_cuda(torch::Tensor input, torch::Tensor bias) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({B, 1, 1, W}, input.options());
    int total_elements = B * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_sum_gelu_add_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_sum_gelu_add_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_sum_gelu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_min_sum_gelu_add_cuda(x, self.bias)