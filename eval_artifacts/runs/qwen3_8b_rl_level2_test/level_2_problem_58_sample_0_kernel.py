import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, const float* bias, 
                                int N, int C, int D, int H, int W, int S, int C_out, 
                                int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D_out * H_out * W_out) return;

    int n = idx / (D_out * H_out * W_out);
    int remainder = idx % (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int d_in = d_out * S - padding;
    int h_in = h_out * S - padding;
    int w_in = w_out * S - padding;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * D * H * W + c * D * H * W + d_in * H * W + h_in * W + w_in;
        float val = input[input_idx];
        max_val = fmaxf(max_val, val);
        sum_val += expf(val - max_val);
    }

    float log_sum = logf(sum_val) + max_val;
    float sigmoid_val = 1.0f / (1.0f + expf(-log_sum));
    float scaled = log_sum * sigmoid_val / 6.0f;

    int output_idx = n * C_out * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = scaled - bias[0];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int S = stride;
    int C_out = 1;
    int D_out = D * S - 2 * padding;
    int H_out = H * S - 2 * padding;
    int W_out = W * S - 2 * padding;

    auto output = torch::empty({N, 1, D_out, H_out, W_out}, input.options());
    int total_elements = N * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        N, C, D, H, W, S,
        C_out, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, int kernel_size, int stride, int padding);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.bias, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0])