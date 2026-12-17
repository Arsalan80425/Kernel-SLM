import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d and Pooling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_pool_kernel(
    const float* input,
    const float* weight,
    float* output,
    int B, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int pool_kernel, int pool_stride,
    int M, int K, int N, int G, int C_per_G,
    int W_out, int H_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * G * H_out * W_out) return;

    int b = idx / (G * H_out * W_out);
    int g = (idx / (H_out * W_out)) % G;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_start = g * C_per_G;
    int c_end = c_start + C_per_G;

    float sum = 0.0f;

    for (int c = c_start; c < c_end; ++c) {
        int h_in_start = h_out * stride - padding;
        int w_in_start = w_out * stride - padding;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W) continue;

                int input_idx = ((b * C + c) * H + h_in) * W + w_in;
                sum += input[input_idx] * weight[(c - c_start) * K * K + kh * K + kw];
            }
        }
    }

    int output_idx = ((b * G + g) * H_out + h_out) * W_out + w_out;
    output[output_idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor fused_conv_transpose_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int pool_kernel,
    int pool_stride
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");

    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int K = weight.size(2);
    int C_per_G = weight.size(1);
    int G = weight.size(0);

    int H_out = (H + 2 * padding - K) / stride + 1;
    int W_out = (W + 2 * padding - K) / stride + 1;

    auto output = torch::empty({B, G, H_out, W_out}, input.options());

    int num_blocks = (B * G * H_out * W_out + 255) / 256;
    fused_conv_transpose_pool_kernel<<<num_blocks, 256>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H, W,
        K, stride, padding,
        pool_kernel, pool_stride,
        K, C_per_G, H_out, G, C_per_G,
        W_out, H_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_pool_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int pool_kernel, int pool_stride);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            dilation=dilation, groups=groups, bias=bias
        )

    def forward(self, x):
        return fused_ops.fused_conv_transpose_pool_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.stride[0], self.conv_transpose.padding[0],
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0]
        )