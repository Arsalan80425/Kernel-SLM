import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused activation functions
source = """
#include <torch/extension.h>

__global__ void fused_softmax_sigmoid_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * D * H * W;
    if (idx >= total_elements) return;

    int n = idx / (D * H * W);
    int dhw = idx % (D * H * W);
    int d = dhw / (H * W);
    int hw = dhw % (H * W);
    int h = hw / W;
    int w = hw % W;

    const float* channels_input = input + n * C * D * H * W + d * H * W * C + h * W * C;
    float* channels_output = output + n * C * D * H * W + d * H * W * C + h * W * C;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        max_val = fmaxf(max_val, channels_input[c * W]);
    }

    float sum_exp = 0.0f;
    for (int c = 0; c < C; ++c) {
        sum_exp += expf(channels_input[c * W] - max_val);
    }

    float inv_sum = 1.0f / sum_exp;
    for (int c = 0; c < C; ++c) {
        float val = expf(channels_input[c * W] - max_val) * inv_sum;
        channels_output[c * W] = 1.0f / (1.0f + expf(-val));
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int total_elements = N * D * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_activation = load_inline(
    name='fused_activation',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_activation.fused_activation_cuda(x)