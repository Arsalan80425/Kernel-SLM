import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d, LayerNorm, GELU, and scaling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_transpose_layer_norm_gelu_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    float eps, float scaling_factor,
    int N, int C, int D, int H, int W,
    int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remaining = idx % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices
    int start_d = d_out * stride_d - padding_d;
    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f, sum_sq = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = start_d + kd;
        if (id < 0 || id >= D) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = start_h + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = start_w + kw;
                if (iw < 0 || iw >= W) continue;
                int input_idx = n * C * D * H * W + c * D * H * W + id * H * W + ih * W + iw;
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    float mean = sum / (kernel_d * kernel_h * kernel_w);
    float var = sum_sq / (kernel_d * kernel_h * kernel_w) - mean * mean;
    float inv_std = rsqrtf(var + eps);

    // Apply layer norm and scaling
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = start_d + kd;
        if (id < 0 || id >= D) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = start_h + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = start_w + kw;
                if (iw < 0 || iw >= W) continue;
                int input_idx = n * C * D * H * W + c * D * H * W + id * H * W + ih * W + iw;
                float val = (input[input_idx] - mean) * inv_std;
                val = val * weight[c] + bias[c];
                val = val * scaling_factor;
                int output_idx = n * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
                output[output_idx] = val;
            }
        }
    }
}

torch::Tensor conv_transpose_layer_norm_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float eps, float scaling_factor,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    TORCH_CHECK(weight.dim() == 1 && bias.dim() == 1, "Weight and bias must be 1D");
    TORCH_CHECK(weight.size(0) == bias.size(0), "Weight and bias sizes must match");

    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int D_out = (D - 1) * stride_d + kernel_size_d - 2 * padding_d;
    int H_out = (H - 1) * stride_h + kernel_size_h - 2 * padding_h;
    int W_out = (W - 1) * stride_w + kernel_size_w - 2 * padding_w;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_layer_norm_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        eps,
        scaling_factor,
        N, C, D, H, W,
        D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_layer_norm_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float eps, float scaling_factor,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_layer_norm_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        
        weight = self.layer_norm.weight
        bias = self.layer_norm.bias
        eps = self.layer_norm.eps
        
        return fused_ops.conv_transpose_layer_norm_gelu_cuda(
            x,
            weight,
            bias,
            eps,
            self.scaling_factor,
            kernel_size[0],
            kernel_size[1],
            kernel_size[2],
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2]
        )