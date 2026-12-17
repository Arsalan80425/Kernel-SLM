import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, LogSumExp, HardSwish, and clamp operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    const float* bias,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride_d - padding[0];
    int h_in_start = h_out * stride_h - padding[1];
    int w_in_start = w_out * stride_w - padding[2];

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int c_in = 0; c_in < C_in; ++c_in) {
        int d_in_end = d_in_start + kernel_d;
        int h_in_end = h_in_start + kernel_h;
        int w_in_end = w_in_start + kernel_w;

        for (int d_in = d_in_start; d_in < d_in_end; ++d_in) {
            for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
                for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    float val = input[input_idx];
                    max_val = fmaxf(max_val, val);
                    sum += expf(val - max_val);
                }
            }
        }
    }

    float log_sum = logf(sum) + max_val;
    float hardswish = log_sum * (fminf(fmaxf(log_sum + 3.0f, 0.0f), 6.0f)) / 6.0f;
    hardswish -= bias[0];
    hardswish = fmaxf(fminf(hardswish, 1.0f), -1.0f);

    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = hardswish;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    torch::Tensor bias
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = input.size(1);
    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_out,
        H_out,
        W_out,
        kernel_size,
        kernel_size,
        kernel_size,
        stride,
        stride,
        stride,
        bias.const_data_ptr<float>(),
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, torch::Tensor bias);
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
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.bias
        )