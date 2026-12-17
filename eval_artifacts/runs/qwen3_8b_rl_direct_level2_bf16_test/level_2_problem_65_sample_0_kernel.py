import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv + AvgPool + Sigmoid + Sum
source = """
#include <torch/extension.h>

__global__ void fused_conv_avgpool_sigmoid_sum_kernel(
    const float* input, float* output,
    int B, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size, int pool_kernel_size,
    int stride, int padding, int dilation,
    int pool_stride, int pool_padding) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B) return;

    int b = idx;
    float sum = 0.0f;

    // Convolution
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                int h_start = h_out * pool_stride - pool_padding;
                int w_start = w_out * pool_stride - pool_padding;

                float conv_val = 0.0f;
                for (int c_out = 0; c_out < C_out; ++c_out) {
                    for (int kh = 0; kh < kernel_size; ++kh) {
                        for (int kw = 0; kw < kernel_size; ++kw) {
                            int h_in = h_start + kh * dilation;
                            int w_in = w_start + kw * dilation;
                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                conv_val += input[b * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in];
                            }
                        }
                    }
                    conv_val /= kernel_size * kernel_size;
                    conv_val = 1.0f / (1.0f + expf(-conv_val));
                    sum += conv_val;
                }
            }
        }
    }

    output[b] = sum;
}

torch::Tensor fused_conv_avgpool_sigmoid_sum_cuda(
    torch::Tensor input,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding,
    int dilation,
    int pool_stride,
    int pool_padding) {

    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = C_in;
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({B}, input.options());

    int block_size = 256;
    int grid_size = (B + block_size - 1) / block_size;

    fused_conv_avgpool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size, pool_kernel_size,
        stride, padding, dilation,
        pool_stride, pool_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_avgpool_sigmoid_sum_cuda(torch::Tensor input, int kernel_size, int pool_kernel_size, int stride, int padding, int dilation, int pool_stride, int pool_padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_avgpool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_avgpool_sigmoid_sum_cuda(
            x,
            self.conv.kernel_size[0],
            self.avg_pool.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0],
            self.avg_pool.stride[0],
            self.avg_pool.padding[0]
        )