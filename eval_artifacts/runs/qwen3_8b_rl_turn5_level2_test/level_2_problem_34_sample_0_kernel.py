import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + LayerNorm + GELU + scaling
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, float scaling_factor,
                             int B, int C, int D, int H, int W, int kernel_D, int kernel_H, int kernel_W,
                             int stride_D, int stride_H, int stride_W, int padding_D, int padding_H, int padding_W,
                             int output_D, int output_H, int output_W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * output_D * output_H * output_W) return;

    int b = idx / (C * output_D * output_H * output_W);
    int remainder = idx % (C * output_D * output_H * output_W);
    int c = remainder / (output_D * output_H * output_W);
    remainder %= (output_D * output_H * output_W);
    int d = remainder / (output_H * output_W);
    remainder %= (output_H * output_W);
    int h = remainder / output_W;
    int w = remainder % output_W;

    float sum = 0.0f;
    for (int kd = -padding_D; kd <= kernel_D - padding_D; ++kd) {
        for (int kh = -padding_H; kh <= kernel_H - padding_H; ++kh) {
            for (int kw = -padding_W; kw <= kernel_W - padding_W; ++kw) {
                int input_d = d + kd;
                int input_h = h + kh;
                int input_w = w + kw;
                if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                    sum += input[b * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w];
                }
            }
        }
    }

    float mean = sum / (kernel_D * kernel_H * kernel_W);
    float variance = 0.0f;
    for (int kd = -padding_D; kd <= kernel_D - padding_D; ++kd) {
        for (int kh = -padding_H; kh <= kernel_H - padding_H; ++kh) {
            for (int kw = -padding_W; kw <= kernel_W - padding_W; ++kw) {
                int input_d = d + kd;
                int input_h = h + kh;
                int input_w = w + kw;
                if (input_d >= 0 && input_d < D && input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                    float val = input[b * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w] - mean;
                    variance += val * val;
                }
            }
        }
    }
    variance /= (kernel_D * kernel_H * kernel_W);

    float normalized = (sum - mean) / sqrtf(variance + eps);
    output[idx] = normalized * gamma[c] + beta[c];
    output[idx] *= scaling_factor;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, float scaling_factor,
                             int kernel_size, int stride, int padding) {
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;

    int output_D = (D - 1) * stride + kernel_size - 2 * padding;
    int output_H = (H - 1) * stride + kernel_size - 2 * padding;
    int output_W = (W - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({B, C, output_D, output_H, output_W}, input.options());

    int total_elements = B * C * output_D * output_H * output_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        scaling_factor,
        B, C, D, H, W,
        kernel_D, kernel_H, kernel_W,
        stride, stride, stride,
        padding, padding, padding,
        output_D, output_H, output_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, float scaling_factor,
                             int kernel_size, int stride, int padding);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        return fused_ops.fused_ops_cuda(
            x,
            self.layer_norm.weight,
            self.layer_norm.bias,
            self.layer_norm.eps,
            self.scaling_factor,
            kernel_size,
            stride,
            padding
        )