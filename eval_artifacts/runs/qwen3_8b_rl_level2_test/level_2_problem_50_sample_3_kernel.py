import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* scale1,
    const float* bias,
    float scale2,
    float* output,
    int N,
    int C,
    int D_in,
    int H_in,
    int W_in,
    int kernel_size,
    int stride,
    int padding,
    int D_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    int n = idx / (C * D_out * H_out * W_out);
    int c = (idx / (D_out * H_out * W_out)) % C;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Compute input window start positions
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                    float val = input[input_idx] * scale1[c];
                    sum += val;
                }
            }
        }
    }

    float avg = sum / (kernel_size * kernel_size * kernel_size);
    avg += bias[c];
    avg *= scale2;
    output[idx] = avg;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor scale1,
    torch::Tensor bias,
    float scale2
) {
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D_in = sizes[2], H_in = sizes[3], W_in = sizes[4];
    int kernel_size = 3, stride = 2, padding = 1;
    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    int total_elements = N * C * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        scale1.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale2,
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        kernel_size, stride, padding,
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor scale1,
    torch::Tensor bias,
    float scale2
);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=3)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.scale1,
            self.bias,
            self.scale2
        )