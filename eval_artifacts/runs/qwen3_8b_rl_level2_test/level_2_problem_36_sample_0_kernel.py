import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for min, sum, GELU, and bias addition
source = """
#include <torch/extension.h>

__global__ void fused_min_sum_gelu_bias_kernel(
    const float* input,
    float* output,
    int N,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    const float* bias) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (H_out * W_out);
    int hw = idx % (H_out * W_out);
    int h = hw / W_out;
    int w = hw % W_out;

    // Compute min over channels (C)
    float min_val = FLT_MAX;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * H_in * W_in + c * H_in * W_in + h * W_in + w;
        float val = input[input_idx];
        min_val = fminf(min_val, val);
    }

    // Sum over height (H_in)
    float sum_val = 0.0f;
    for (int h_in = 0; h_in < H_in; ++h_in) {
        sum_val += min_val;
    }

    // Apply GELU approximation (Tanh version)
    float gelu = sum_val * 0.5f * (1.0f + tanhf(0.7978845608f * (sum_val + 0.044715f * sum_val * sum_val * sum_val)));

    // Add bias (broadcasted to (N, 1, 1))
    int output_idx = n * H_out * W_out + h * W_out + w;
    output[output_idx] = gelu + bias[0];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = bias.size(0);
    int W_out = 1;

    auto output = torch::empty({N, 1, H_out, W_out}, input.options());

    int total_elements = N * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_min_sum_gelu_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        bias.const_data_ptr<float>()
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
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.bias)