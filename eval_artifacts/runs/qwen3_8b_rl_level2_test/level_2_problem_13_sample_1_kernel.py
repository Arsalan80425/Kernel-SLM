import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_softmax_tanh_scale_kernel(const float* input, const float* bias, float scaling_factor, float* output, 
                                                int B, int C, int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D_out * H_out * W_out) return;

    int b = idx / (D_out * H_out * W_out);
    int remainder = idx % (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c = blockIdx.y;
    if (c >= C) return;

    const float* input_ptr = input + b * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out;
    const float* bias_ptr = bias + c;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < D_out; i += blockDim.x) {
        max_val = fmaxf(max_val, input_ptr[i * H_out * W_out]);
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D_out; i += blockDim.x) {
        float val = input_ptr[i * H_out * W_out] - max_val;
        sum += expf(val);
    }

    float inv_sum = 1.0f / sum;
    float result = (expf((input_ptr[threadIdx.x] - max_val) * inv_sum) * inv_sum) * scaling_factor;

    output[idx * C + c] = result;
}

torch::Tensor fused_softmax_tanh_scale_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    int B = input.size(0);
    int C = input.size(1);
    int D_out = input.size(2);
    int H_out = input.size(3);
    int W_out = input.size(4);

    auto output = torch::empty({B, C, D_out, H_out, W_out}, input.options());

    int total_blocks = B * D_out * H_out * W_out;
    dim3 grid(total_blocks, C);
    dim3 block(256);

    fused_softmax_tanh_scale_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        B, C, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_tanh_scale_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_tanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_softmax_tanh_scale_cuda(x, self.bias, self.scaling_factor)
        return x