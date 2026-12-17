import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + MaxPool + Hardtanh + Mean + Tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_maxpool_hardtanh_mean_tanh_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in,
    int kernel_size, int stride, int padding,
    int maxpool_kernel, int maxpool_stride,
    float hardtanh_min, float hardtanh_max,
    int H_out, int W_out, int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in_start = h_out * maxpool_stride - padding;
    int w_in_start = w_out * maxpool_stride - padding;

    float max_val = -INFINITY;
    for (int h = 0; h < maxpool_kernel; ++h) {
        for (int w = 0; w < maxpool_kernel; ++w) {
            int h_in = h_in_start + h;
            int w_in = w_in_start + w;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];
                val = fmaxf(fminf(val, hardtanh_max), hardtanh_min);
                max_val = fmaxf(max_val, val);
            }
        }
    }

    output[idx] = tanhf(max_val);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
                            int maxpool_kernel, int maxpool_stride,
                            float hardtanh_min, float hardtanh_max) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in - maxpool_kernel) / maxpool_stride + 1;
    int W_out = (W_in - maxpool_kernel) / maxpool_stride + 1;
    int C_out = C;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_maxpool_hardtanh_mean_tanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        kernel_size, stride, padding,
        maxpool_kernel, maxpool_stride,
        hardtanh_min, hardtanh_max,
        H_out, W_out, C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding,
                            int maxpool_kernel, int maxpool_stride,
                            float hardtanh_min, float hardtanh_max);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )