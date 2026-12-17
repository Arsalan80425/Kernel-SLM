import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused 3D transposed conv, logsumexp, activation, and clamp
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_conv_transpose_logsumexp_hardswish_clamp_kernel(
    const float* input, float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    float* bias,
    int num_output_elements) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_elements) return;

    // Compute output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride_D - padding_D;
    int h_in_start = h_out * stride_H - padding_H;
    int w_in_start = w_out * stride_W - padding_W;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int c_in = 0; c_in < C; ++c_in) {
        int d_in_end = d_in_start + kernel_D;
        int h_in_end = h_in_start + kernel_H;
        int w_in_end = w_in_start + kernel_W;

        if (d_in_end > D_in || h_in_end > H_in || w_in_end > W_in) {
            continue;
        }

        float val = input[((n * C + c_in) * D_in + d_in_start) * H_in * W_in + h_in_start * W_in + w_in_start];
        max_val = fmaxf(max_val, val);
        sum += expf(val - max_val);
    }

    if (sum > 0) {
        float log_sum = logf(sum) + max_val;
        float hardswish = (log_sum + 3.0f) / 6.0f * log_sum;
        hardswish = fmaxf(fminf(hardswish, 6.0f), -6.0f);
        output[idx] = hardswish - bias[0];
    } else {
        output[idx] = 0.0f - bias[0];
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int C_out, int kernel_D, int kernel_H, int kernel_W,
                             int stride_D, int stride_H, int stride_W,
                             int padding_D, int padding_H, int padding_W,
                             torch::Tensor bias) {

    // Calculate output dimensions
    int D_out = (input.size(2) + 2 * padding_D - kernel_D) / stride_D + 1;
    int H_out = (input.size(3) + 2 * padding_H - kernel_H) / stride_H + 1;
    int W_out = (input.size(4) + 2 * padding_W - kernel_W) / stride_W + 1;

    // Create output tensor
    auto output = torch::empty({input.size(0), C_out, D_out, H_out, W_out}, input.options());

    int num_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    fused_conv_transpose_logsumexp_hardswish_clamp_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0), C_out, input.size(2), input.size(3), input.size(4),
        C_out, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        bias.const_data_ptr<float>(),
        num_output_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int C_out, int kernel_D, int kernel_H, int kernel_W,
                             int stride_D, int stride_H, int stride_W,
                             int padding_D, int padding_H, int padding_W,
                             torch::Tensor bias);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.out_channels,
            kernel_size[0],
            kernel_size[1],
            kernel_size[2],
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            self.bias
        )