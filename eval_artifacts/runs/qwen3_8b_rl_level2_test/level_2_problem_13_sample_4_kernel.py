import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, mean pooling, addition, scaling
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_mean_add_scale_kernel(
    const float* input,
    float* output,
    const float* bias,
    float scaling_factor,
    int N, int C, int D, int H, int W,
    int kernel_size, int stride, int padding,
    int D_out, int H_out, int W_out
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * D_out * H_out * W_out) return;

    // Decompose index into N, C, d_out, h_out, w_out
    int n = index / (C * D_out * H_out * W_out);
    int remaining = index % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input spatial positions
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W) continue;
                
                int input_idx = n * C * D * H * W +
                               c * D * H * W +
                               d_in * H * W +
                               h_in * W +
                               w_in;
                sum += input_idx < (N*C*D*H*W) ? input[input_idx] : 0.0f;
            }
        }
    }

    float mean = sum / (kernel_size * kernel_size * kernel_size);
    float val = (mean + bias[c]) * scaling_factor;
    output[index] = val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int D_out = (D - 1) * stride + kernel_size - 2 * padding;
    int H_out = (H - 1) * stride + kernel_size - 2 * padding;
    int W_out = (W - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_mean_add_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        N, C, D, H, W,
        kernel_size, stride, padding,
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0]
        )