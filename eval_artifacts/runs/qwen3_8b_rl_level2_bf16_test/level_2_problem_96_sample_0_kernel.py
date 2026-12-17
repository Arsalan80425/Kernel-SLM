import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_clamp_kernel(const float* input, float* output, int size, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(min_val, fminf(input[idx], max_val));
    }
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    fused_clamp_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, min_val, max_val);
    return output;
}

__global__ void fused_conv_transpose_max_pool_avg_clamp_kernel(
    const float* input,
    float* output,
    int N,
    int C,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    float scale,
    int maxpool_kernel_d,
    int maxpool_kernel_h,
    int maxpool_kernel_w,
    int maxpool_stride_d,
    int maxpool_stride_h,
    int maxpool_stride_w
) {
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

    int d_in_start = d_out * stride_d - (kernel_d / 2);
    int h_in_start = h_out * stride_h - (kernel_h / 2);
    int w_in_start = w_out * stride_w - (kernel_w / 2);

    float max_val = -INFINITY;
    for (int dd = d_in_start; dd < d_in_start + kernel_d; ++dd) {
        for (int dh = h_in_start; dh < h_in_start + kernel_h; ++dh) {
            for (int dw = w_in_start; dw < w_in_start + kernel_w; ++dw) {
                if (dd >= 0 && dd < D_in && dh >= 0 && dh < H_in && dw >= 0 && dw < W_in) {
                    int input_idx = n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + dd * H_in * W_in + dh * W_in + dw;
                    float val = input[input_idx] * scale;
                    max_val = fmaxf(max_val, val);
                }
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float scale, int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
                             int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - 1) * scale + 1;
    int H_out = (H_in - 1) * scale + 1;
    int W_out = (W_in - 1) * scale + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    int num_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    fused_conv_transpose_max_pool_avg_clamp_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w,
        scale, maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w,
        maxpool_stride_d, maxpool_stride_h, maxpool_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor fused_ops_cuda(torch::Tensor input, float scale, int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
                             int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['clamp_cuda', 'fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool_kernel_size = maxpool_kernel_size
        self.maxpool_stride = (1, 1, 1)

    def forward(self, x):
        scale = self.scale
        maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w = self.maxpool_kernel_size
        maxpool_stride_d, maxpool_stride_h, maxpool_stride_w = self.maxpool_stride
        return fused_ops.fused_ops_cuda(x, scale, maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w,
                                        maxpool_stride_d, maxpool_stride_h, maxpool_stride_w)