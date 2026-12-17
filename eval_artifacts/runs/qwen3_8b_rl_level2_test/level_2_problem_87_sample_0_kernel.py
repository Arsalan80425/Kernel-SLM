import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, and Mish activation
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_conv_sub_mish_kernel(
    const float* input, const float* weight, const float* bias,
    float subtract1, float subtract2, float* output,
    int B, int C, int H, int W, int kernel_size, int stride, int pad
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = h + kh - kernel_size / 2 + pad;
            int input_w = w + kw - kernel_size / 2 + pad;

            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
                sum += input[input_idx];
            }
        }
    }

    sum = sum * weight[c] + bias[c];
    sum -= subtract1;
    sum -= subtract2;

    float softplus = log1pf(expf(sum));
    float tanh_val = tanhf(softplus);
    output[idx] = sum * tanh_val;
}

torch::Tensor fused_conv_sub_mish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float subtract1, float subtract2, int kernel_size, int stride, int pad
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int total_elements = B * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_sub_mish_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        subtract1, subtract2,
        output.mutable_data_ptr<float>(),
        B, C, H, W, kernel_size, stride, pad
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_sub_mish_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float subtract1, float subtract2, int kernel_size, int stride, int pad
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_sub_mish_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        return fused_ops.fused_conv_sub_mish_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.subtract_value_1,
            self.subtract_value_2,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0]
        )