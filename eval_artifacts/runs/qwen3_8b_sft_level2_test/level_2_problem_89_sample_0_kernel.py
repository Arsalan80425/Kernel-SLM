import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* subtract, float* output, int N, int C, int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D_out * H_out * W_out) return;

    int n = idx / (D_out * H_out * W_out);
    int dhw = idx % (D_out * H_out * W_out);
    int d = dhw / (H_out * W_out);
    int hw = dhw % (H_out * W_out);
    int h = hw / W_out;
    int w = hw % W_out;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = ((n * C + c) * D_out + d) * H_out * W_out + h * W_out + w;
        float val = input[input_idx];
        max_val = fmaxf(max_val, val);
    }

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = ((n * C + c) * D_out + d) * H_out * W_out + h * W_out + w;
        sum += expf(input[input_idx] - max_val);
    }
    float inv_sum = 1.0f / sum;

    for (int c = 0; c < C; ++c) {
        int input_idx = ((n * C + c) * D_out + d) * H_out * W_out + h * W_out + w;
        float val = (expf(input[input_idx] - max_val) * inv_sum) - subtract[c];
        val = val * sigmoidf(val);
        output[((n * C + c) * D_out + d) * H_out * W_out + h * W_out + w] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions for ConvTranspose3d
    int D_out = (D_in - 1) * 2 + 1;
    int H_out = (H_in - 1) * 2 + 1;
    int W_out = (W_in - 1) * 2 + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        subtract.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract);
"""

# Compile and load the CUDA extension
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
        self.subtract = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        return fused_ops.fused_ops_cuda(x, self.subtract)