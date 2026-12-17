import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Scale + Min
source = """
#include <torch/extension.h>

__global__ void fused_conv_scale_min_kernel(
    const float* input, const float* weight, const float* bias,
    float scale, float* output,
    int C, int H_out, int W_out, int B, int S
) {
    int batch = blockIdx.x;
    int h = blockIdx.y;
    int w = blockIdx.z;

    if (batch >= B || h >= H_out || w >= W_out) return;

    int idx = ((batch * S + h) * S + w) * C;
    float min_val = INFINITY;

    for (int c = 0; c < C; ++c) {
        int input_idx = idx + c;
        float val = input[input_idx];
        val = val * scale;
        min_val = fminf(min_val, val);
    }

    output[idx] = min_val;
}

torch::Tensor fused_conv_scale_min_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scale, int kernel_size, int stride
) {
    int B = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in - kernel_size) / stride + 1;
    int W_out = (W_in - kernel_size) / stride + 1;

    auto output = torch::empty({B, 1, H_out, W_out}, input.options());

    dim3 block(1, H_out, W_out);
    dim3 grid(B);

    fused_conv_scale_min_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(), weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(), scale, output.mutable_data_ptr<float>(),
        C, H_out, W_out, B, stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_scale_min_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scale, int kernel_size, int stride
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_scale_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_conv_scale_min_cuda(
            x, self.conv.weight, self.conv.bias,
            self.scale_factor, self.conv.kernel_size[0], self.conv.stride
        )