import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(
    const float* input,
    float* output,
    float* scale,
    int B,
    int C,
    int D_out,
    int H_out,
    int W_out,
    float clamp_min,
    float clamp_max,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate 5D indices
    int b = idx / (C * D_out * H_out * W_out);
    int rem = idx % (C * D_out * H_out * W_out);
    int c = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int dhw = rem;
    int d = dhw / (H_out * W_out);
    rem %= (H_out * W_out);
    int h = rem / W_out;
    int w = rem % W_out;

    // Clamp and apply scale
    float val = input[idx];
    val = fmaxf(clamp_min, fminf(val, clamp_max));
    val *= scale[c];

    // Compute softmax denominator
    float sum = 0.0f;
    for (int i = 0; i < D_out * H_out * W_out; ++i) {
        int idx2 = b * C * D_out * H_out * W_out + c * D_out * H_out * W_out + i;
        sum += fmaxf(clamp_min, fminf(input[idx2], clamp_max)) * scale[c];
    }

    // Compute softmax and apply scale
    float exp_val = expf(val) / sum;
    output[idx] = exp_val * scale[c];
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scale, float clamp_min, float clamp_max) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int D_out = input.size(2);
    int H_out = input.size(3);
    int W_out = input.size(4);
    int total_elements = B * C * D_out * H_out * W_out;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scale.data_ptr<float>(),
        B, C, D_out, H_out, W_out,
        clamp_min, clamp_max,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scale, float clamp_min, float clamp_max);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

    def forward(self, x):
        x = self.avg_pool(x)
        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(x, self.scale, self.clamp_min, self.clamp_max)
        return x