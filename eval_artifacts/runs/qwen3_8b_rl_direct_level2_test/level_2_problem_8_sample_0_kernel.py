import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_div_max_avg_add_sum_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pool_d, int pool_h, int pool_w,
    int sum_dim,
    float divisor,
    int C_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out) return;

    int n = idx / C_out;
    int c_out = idx % C_out;

    // Conv3d output dimensions
    int D_out = (D - kernel_d) / stride_d + 1;
    int H_out = (H - kernel_h) / stride_h + 1;
    int W_out = (W - kernel_w) / stride_w + 1;

    // Max pooling output dimensions
    int D_mp = (D_out - pool_d) / pool_d + 1;
    int H_mp = (H_out - pool_h) / pool_h + 1;
    int W_mp = (W_out - pool_w) / pool_w + 1;

    // Global average pooling reduces to 1x1x1
    float sum_val = 0.0f;

    for (int d = 0; d < D_mp; ++d) {
        for (int h = 0; h < H_mp; ++h) {
            for (int w = 0; w < W_mp; ++w) {
                int input_d = d * pool_d;
                int input_h = h * pool_h;
                int input_w = w * pool_w;

                for (int c_in = 0; c_in < C; ++c_in) {
                    for (int dd = 0; dd < kernel_d; ++dd) {
                        for (int dh = 0; dh < kernel_h; ++dh) {
                            for (int dw = 0; dw < kernel_w; ++dw) {
                                int input_n = n;
                                int input_c = c_in;
                                int input_d_in = input_d + dd;
                                int input_h_in = input_h + dh;
                                int input_w_in = input_w + dw;

                                if (input_d_in < D && input_h_in < H && input_w_in < W) {
                                    int input_idx = input_n * C * D * H * W +
                                                    input_c * D * H * W +
                                                    input_d_in * H * W +
                                                    input_h_in * W +
                                                    input_w_in;
                                    sum_val += input[input_idx] / divisor;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Add bias
    int bias_idx = c_out * 1 * 1 * 1;
    sum_val += input[bias_idx];

    // Sum along specified dimension
    if (sum_dim == 1) {
        output[idx] = sum_val;
    } else if (sum_dim == 2) {
        output[idx] = sum_val;
    } else if (sum_dim == 3) {
        output[idx] = sum_val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w,
                            int stride_d, int stride_h, int stride_w,
                            int pool_d, int pool_h, int pool_w,
                            int sum_dim, float divisor, int C_out) {
    auto output = torch::empty({input.size(0), C_out}, input.options());

    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int total_elements = N * C_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_div_max_avg_add_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pool_d, pool_h, pool_w,
        sum_dim,
        divisor,
        C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w,
                            int stride_d, int stride_h, int stride_w,
                            int pool_d, int pool_h, int pool_w,
                            int sum_dim, float divisor, int C_out);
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
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv.kernel_size
        stride_d, stride_h, stride_w = self.conv.stride
        pool_d, pool_h, pool_w = self.max_pool.kernel_size
        C_out = self.conv.out_channels
        return fused_ops.fused_ops_cuda(
            x, kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            pool_d, pool_h, pool_w,
            self.sum_dim, self.divisor, C_out
        )