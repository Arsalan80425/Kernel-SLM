import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + MaxPool3d + LogSumExp + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_pool_logsumexp_relu_kernel(
    const float* input, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int pool_d, int pool_h, int pool_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w,
    int input_stride_n, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_d, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window for convolution
    int d_start = d_out * pool_stride_d - padding_d;
    int h_start = h_out * pool_stride_h - padding_h;
    int w_start = w_out * pool_stride_w - padding_w;

    // Find max in window
    float max_val = -INFINITY;
    for(int dd = d_start; dd < d_start + pool_d; ++dd) {
        for(int dh = h_start; dh < h_start + pool_h; ++dh) {
            for(int dw = w_start; dw < w_start + pool_w; ++dw) {
                if(dd >=0 && dd < D_in && dh >=0 && dh < H_in && dw >=0 && dw < W_in) {
                    int input_idx = n * input_stride_n +
                                   c_out * input_stride_c +
                                   dd * input_stride_d +
                                   dh * input_stride_h +
                                   dw * input_stride_w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    // Apply logsumexp and ReLU
    float sum = 0.0f;
    for(int dd = d_start; dd < d_start + pool_d; ++dd) {
        for(int dh = h_start; dh < h_start + pool_h; ++dh) {
            for(int dw = w_start; dw < w_start + pool_w; ++dw) {
                if(dd >=0 && dd < D_in && dh >=0 && dh < H_in && dw >=0 && dw < W_in) {
                    int input_idx = n * input_stride_n +
                                   c_out * input_stride_c +
                                   dd * input_stride_d +
                                   dh * input_stride_h +
                                   dw * input_stride_w;
                    sum += expf(input[input_idx] - max_val);
                }
            }
        }
    }
    float log_sum = logf(sum) + max_val;
    log_sum = fmaxf(log_sum, 0.0f);

    // Write output
    int output_idx = n * output_stride_n +
                   c_out * output_stride_c +
                   d_out * output_stride_d +
                   h_out * output_stride_h +
                   w_out * output_stride_w;
    output[output_idx] = log_sum;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int C_out, int kernel_d, int kernel_h, int kernel_w,
                             int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                             int pool_d, int pool_h, int pool_w, int pool_stride_d, int pool_stride_h, int pool_stride_w) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2*padding_d - kernel_d)/stride_d + 1;
    int H_out = (H_in + 2*padding_h - kernel_h)/stride_h + 1;
    int W_out = (W_in + 2*padding_w - kernel_w)/stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_pool_logsumexp_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        pool_d, pool_h, pool_w,
        pool_stride_d, pool_stride_h, pool_stride_w,
        input.stride(0), input.stride(1), input.stride(2), input.stride(3), input.stride(4),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3), output.stride(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int C_out, int kernel_d, int kernel_h, int kernel_w,
                             int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                             int pool_d, int pool_h, int pool_w, int pool_stride_d, int pool_stride_h, int pool_stride_w);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv.kernel_size
        stride_d, stride_h, stride_w = self.conv.stride
        padding_d, padding_h, padding_w = self.conv.padding
        pool_d, pool_h, pool_w = self.max_pool.kernel_size
        pool_stride_d, pool_stride_h, pool_stride_w = self.max_pool.stride
        
        return fused_ops.fused_ops_cuda(
            x, self.conv.out_channels,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w,
            pool_d, pool_h, pool_w,
            pool_stride_d, pool_stride_h, pool_stride_w
        )