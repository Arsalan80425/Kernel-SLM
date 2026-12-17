import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* scale1, const float* bias, const float* scale2, float* output, 
                                 int N, int C, int D_in, int H_in, int W_in, int D_out, int H_out, int W_out,
                                 int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Compute output 5D indices
    int n = idx / (C * D_out * H_out * W_out);
    int remaining = idx % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining = remaining % (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining = remaining % (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Compute input 5D indices
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C * D_in * H_in * W_in + 
                              c * D_in * H_in * W_in + 
                              d_in * H_in * W_in + 
                              h_in * W_in + 
                              w_in;
                sum += input[input_idx] * scale1[c];
            }
        }
    }

    sum /= (kernel_size * kernel_size * kernel_size);
    sum += bias[c];
    sum *= scale2[c];

    int output_idx = n * C * D_out * H_out * W_out + 
                   c * D_out * H_out * W_out + 
                   d_out * H_out * W_out + 
                   h_out * W_out + 
                   w_out;
    output[output_idx] = sum;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scale1, torch::Tensor bias, torch::Tensor scale2,
                             int kernel_size, int stride, int padding) {
    auto input_sizes = input.sizes();
    int N = input_sizes[0];
    int C = input_sizes[1];
    int D_in = input_sizes[2];
    int H_in = input_sizes[3];
    int W_in = input_sizes[4];

    int D_out = (D_in + 2*padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2*padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2*padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    int total_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        scale1.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale2.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in, D_out, H_out, W_out,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scale1, torch::Tensor bias, torch::Tensor scale2,
                             int kernel_size, int stride, int padding);
"""

# Load CUDA extension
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
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.scale1,
            self.bias,
            self.scale2,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0]
        )