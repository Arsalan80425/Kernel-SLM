import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose, softmax, bias, scaling, and sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_softmax_bias_scale_sigmoid_kernel(
    const float* input, const float* bias, float scaling_factor, float* output,
    int B, int C, int H, int W, int C_in, int H_out, int W_out, int H_in, int W_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H * W) return;

    int b = idx / (C * H * W);
    int rem = idx % (C * H * W);
    int c = rem / (H * W);
    rem = rem % (H * W);
    int h = rem / W;
    int w = rem % W;

    float val = input[idx];
    float max_val = -INFINITY;
    for (int i = 0; i < C_in; ++i) {
        float tmp = input[idx + i * H_out * W_out];
        max_val = fmaxf(max_val, tmp);
    }

    float sum = 0.0f;
    for (int i = 0; i < C_in; ++i) {
        float tmp = input[idx + i * H_out * W_out];
        sum += expf(tmp - max_val);
    }
    float softmax_val = expf(val - max_val) / sum;

    float result = (softmax_val + bias[c]) * scaling_factor;
    result = 1.0f / (1.0f + expf(-result));
    output[idx] = result;
}

torch::Tensor fused_softmax_bias_scale_sigmoid_cuda(
    torch::Tensor input, torch::Tensor bias, float scaling_factor
) {
    auto output = torch::empty_like(input);
    int B = input.size(0), C = input.size(1), H = input.size(2), W = input.size(3);
    int C_in = input.size(1), H_out = input.size(2), W_out = input.size(3);

    const int block_size = 256;
    int num_elements = B * C * H * W;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_softmax_bias_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        B, C, H, W,
        C_in, H_out, W_out,
        input.size(2), input.size(3)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_bias_scale_sigmoid_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_bias_scale_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_softmax_bias_scale_sigmoid_cuda(x, self.bias, self.scaling_factor)