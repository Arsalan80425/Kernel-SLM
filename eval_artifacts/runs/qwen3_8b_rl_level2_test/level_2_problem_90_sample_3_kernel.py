import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, const float* sum_tensor, float* output, 
                             int N, int C, int D, int H, int W, 
                             int D_out, int H_out, int W_out, 
                             int kernel_size, float negative_slope, 
                             int sum_tensor_stride_c) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int d_start = d_out * (kernel_size - 1) / 2;
    int h_start = h_out * (kernel_size - 1) / 2;
    int w_start = w_out * (kernel_size - 1) / 2;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d = d_start + kd;
        if (d >= D) break;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h = h_start + kh;
            if (h >= H) break;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w = w_start + kw;
                if (w >= W) break;
                int input_idx = n * C * D * H * W + 
                               c * D * H * W + 
                               d * H * W + 
                               h * W + 
                               w;
                sum += input[input_idx];
            }
        }
    }

    float leaky_relu = sum * (sum >= 0.0f ? 1.0f : negative_slope);
    leaky_relu += sum_tensor[c * sum_tensor_stride_c];
    leaky_relu = fmaxf(-1.0f, fminf(leaky_relu, 1.0f));
    float gelu = leaky_relu * 0.5f * (1.0f + tanhf(0.7978845608f * (leaky_relu + 0.044715f * leaky_relu * leaky_relu * leaky_relu)));

    int output_idx = n * C * D_out * H_out * W_out + 
                     c * D_out * H_out * W_out + 
                     d_out * H_out * W_out + 
                     h_out * W_out + 
                     w_out;
    output[output_idx] = gelu;
}

torch::Tensor fused_kernel_cuda(torch::Tensor input, torch::Tensor sum_tensor, int kernel_size, float negative_slope) {
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D = sizes[2], H = sizes[3], W = sizes[4];
    int D_out = (D - kernel_size + 1) / 2 + 1;
    int H_out = (H - kernel_size + 1) / 2 + 1;
    int W_out = (W - kernel_size + 1) / 2 + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_tensor.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        D_out, H_out, W_out,
        kernel_size,
        negative_slope,
        sum_tensor.stride(1)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_kernel_cuda(torch::Tensor input, torch::Tensor sum_tensor, int kernel_size, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_kernel_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        negative_slope = 0.2
        return fused_ops.fused_kernel_cuda(x, self.sum_tensor, kernel_size, negative_slope)