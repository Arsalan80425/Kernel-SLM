import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D Conv + MaxPool + LogSumExp + ReLU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

__global__ void conv_maxpool_logsumexp_relu_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int kernel_size_d, int kernel_size_h, int kernel_size_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window for convolution
    int d_start = d_out * stride_d - pad_d;
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        for (int kh = 0; kh < kernel_size_h; ++kh) {
            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                if (d_in < 0 || d_in >= D_in || h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
                    continue;
                }

                int c_in = c_out;
                int input_idx = n * C_in * D_in * H_in * W_in +
                               c_in * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    // Compute logsumexp and ReLU
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        for (int kh = 0; kh < kernel_size_h; ++kh) {
            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                if (d_in < 0 || d_in >= D_in || h_in < 0 || h_in >= H_in || w_in < 0 || w_in >= W_in) {
                    continue;
                }

                int c_in = c_out;
                int input_idx = n * C_in * D_in * H_in * W_in +
                               c_in * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;
                sum += expf(input[input_idx] - max_val);
            }
        }
    }
    float log_sum = max_val + logf(sum);
    log_sum = fmaxf(log_sum, 0.0f);
    output[idx] = log_sum;
}

torch::Tensor conv_maxpool_logsumexp_relu_cuda(
    torch::Tensor input,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = C_in;
    int D_out = (D_in + 2 * pad_d - kernel_size_d) / stride_d + 1;
    int H_out = (H_in + 2 * pad_h - kernel_size_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - kernel_size_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_maxpool_logsumexp_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        kernel_size_d, kernel_size_h, kernel_size_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_maxpool_logsumexp_relu_cuda(
    torch::Tensor input,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w
);
"""

# Load the CUDA extension
conv_ops = load_inline(
    name='conv_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_maxpool_logsumexp_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        kernel_size = (self.conv.kernel_size[0], self.conv.kernel_size[1], self.conv.kernel_size[2])
        stride = (self.conv.stride[0], self.conv.stride[1], self.conv.stride[2])
        padding = (self.conv.padding[0], self.conv.padding[1], self.conv.padding[2])
        return conv_ops.conv_maxpool_logsumexp_relu_cuda(
            x,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2]
        )