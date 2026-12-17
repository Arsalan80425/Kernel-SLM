import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused softmax, add bias, scale, and sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_softmax_add_bias_scale_sigmoid_kernel(
    const float* input,
    float* output,
    const float* bias,
    float scaling_factor,
    int N,
    int C,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int c = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float val = input[i * C * H * W + c * H * W + h * W + w];
        max_val = fmaxf(max_val, val);
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float val = input[i * C * H * W + c * H * W + h * W + w];
        sum += expf(val - max_val);
    }
    float inv_sum = 1.0f / sum;

    float val = inv_sum * expf((max_val + bias[c]) * scaling_factor);
    output[idx] = 1.0f / (1.0f + expf(-val));
}

torch::Tensor fused_softmax_add_bias_scale_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int num_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_softmax_add_bias_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_add_bias_scale_sigmoid_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_add_bias_scale_sigmoid_cuda'],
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
        return fused_ops.fused_softmax_add_bias_scale_sigmoid_cuda(x, self.bias, self.scaling_factor)