import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernels for ConvTranspose3d, scaling, average pooling, bias, and scaling
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDAMathCompat.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, WARP_SIZE);
    }
    return val;
}

__global__ void fused_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int D_in, H_in, W_in,
    int kernel_d, kernel_h, kernel_w,
    int stride_d, stride_h, stride_w,
    int pad_d, pad_h, pad_w,
    float scale1, float scale2,
    int D_out, H_out, W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_in * D_out * H_out * W_out) return;

    int n = idx / (C_in * D_out * H_out * W_out);
    int c_in = (idx / (D_out * H_out * W_out)) % C_in;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int d_in_start = d_out * stride_d - pad_d;
    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;

    float sum = 0.0f;

    for (int c_out = 0; c_out < C_in; ++c_out) {
        int d_in_end = d_in_start + kernel_d;
        int h_in_end = h_in_start + kernel_h;
        int w_in_end = w_in_start + kernel_w;

        for (int d_in = d_in_start; d_in < d_in_end; ++d_in) {
            if (d_in >= D_in || d_in < 0) continue;
            for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
                if (h_in >= H_in || h_in < 0) continue;
                for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                    if (w_in >= W_in || w_in < 0) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_out * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    sum += input[input_idx] * weight[c_in * C_in * kernel_d * kernel_h * kernel_w +
                                                    c_out * kernel_d * kernel_h * kernel_w +
                                                    d_in - d_in_start * stride_d * H_in * W_in +
                                                    h_in - h_in_start * stride_h * W_in +
                                                    w_in - w_in_start * stride_w];
                }
            }
        }
    }

    sum = warp_reduce_sum(sum);
    if (threadIdx.x % WARP_SIZE == 0) {
        sum = (sum * scale1 + bias[c_out]) * scale2;
        output[idx] = sum;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scale1, float scale2,
    int kernel_size, int stride, int padding,
    int input_depth, input_height, input_width,
    int output_depth, output_height, output_width
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    auto output = torch::empty({N, C_out, output_depth, output_height, output_width}, input.options());

    int total_elements = N * C_in * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        scale1, scale2,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float scale1, float scale2,
    int kernel_size, int stride, int padding,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width
);
"""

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
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        input_depth, input_height, input_width = x.size(2), x.size(3), x.size(4)
        output_depth, output_height, output_width = self.conv_transpose.output_size(x)
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.scale1.item(),
            self.scale2.item(),
            kernel_size,
            stride,
            padding,
            input_depth,
            input_height,
            input_width,
            output_depth,
            output_height,
            output_width
        )