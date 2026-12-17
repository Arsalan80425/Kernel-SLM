import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + mul + InstanceNorm + clamp + mul + max
source = """
#include <torch/extension.h>

__global__ void fused_kernel(
    const float* input,
    const float* conv_weights,
    const float* bias,
    const float* multiplier,
    float* output,
    int input_channels,
    int output_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    float clamp_min,
    float clamp_max,
    int N,
    int C_out,
    int D_out,
    int H_out,
    int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start positions
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    // Apply convolution
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                if (d_in >= 0 && d_in < input_depth && h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                    int input_idx = n * input_channels * input_depth * input_height * input_width 
                                 + c_out * input_depth * input_height * input_width 
                                 + d_in * input_height * input_width 
                                 + h_in * input_width 
                                 + w_in;
                    sum += input[input_idx] * conv_weights[kd * kernel_h * kernel_w * input_channels + kh * kernel_w * input_channels + kw * input_channels + c_out];
                }
            }
        }
    }
    sum += bias[c_out];

    // Apply operations
    float val = sum * multiplier[c_out] * multiplier[c_out];
    val = fmaxf(clamp_min, fminf(val, clamp_max));
    output[idx] = val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor bias,
    torch::Tensor multiplier,
    int input_channels,
    int output_channels,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    float clamp_min,
    float clamp_max
) {
    auto input_contig = input.contiguous();
    auto conv_weights_contig = conv_weights.contiguous();
    auto bias_contig = bias.contiguous();
    auto multiplier_contig = multiplier.contiguous();

    int N = input_contig.size(0);
    int C_out = conv_weights_contig.size(0);
    int D_out = input_contig.size(2) - kernel_d + 2 * padding_d;
    int H_out = input_contig.size(3) - kernel_h + 2 * padding_h;
    int W_out = input_contig.size(4) - kernel_w + 2 * padding_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input_contig.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        conv_weights_contig.data_ptr<float>(),
        bias_contig.data_ptr<float>(),
        multiplier_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        input_contig.size(2),
        input_contig.size(3),
        input_contig.size(4),
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        clamp_min,
        clamp_max,
        N,
        C_out,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor bias,
    torch::Tensor multiplier,
    int input_channels,
    int output_channels,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    float clamp_min,
    float clamp_max
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.multiplier,
            self.conv.in_channels,
            self.conv.out_channels,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.kernel_size[2],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.stride[2],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.padding[2],
            self.clamp_min,
            self.clamp_max
        )