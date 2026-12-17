import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for ConvTranspose3d + BatchNorm3d + MeanSubtraction
source = """
#include <torch/extension.h>

__global__ void conv_transpose_batchnorm_mean_kernel(
    const float* input, const float* conv_weight, const float* conv_bias,
    const float* bn_weight, const float* bn_bias, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices for convolution
    int d_in_start = d_out * stride_d - pad_d;
    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        for (int kh = 0; kh < kernel_size_h; ++kh) {
            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C_in * D_in * H_in * W_in +
                                    c_out * kernel_size_d * kernel_size_h * kernel_size_w * D_in * H_in * W_in +
                                    (d_in * kernel_size_h * kernel_size_w + h_in * kernel_size_w + w_in) * C_in * H_in * W_in +
                                    (d_in_start + kd) * kernel_size_h * kernel_size_w * C_in * H_in * W_in +
                                    (h_in_start + kh) * kernel_size_w * C_in * H_in * W_in +
                                    (w_in_start + kw) * C_in * H_in * W_in;
                    
                    float val = input[input_idx];
                    sum += val;
                }
            }
        }
    }

    // ConvTranspose + Bias
    float conv_out = sum * conv_weight[c_out * C_in] + (conv_bias ? conv_bias[c_out] : 0.0f);

    // BatchNorm + MeanSubtraction
    float mean = bn_bias ? bn_bias[c_out] : 0.0f;
    float var = bn_weight ? bn_weight[c_out] : 1.0f;
    float inv_std = rsqrtf(var + eps);
    output[idx] = (conv_out - mean) * inv_std - mean;
}

torch::Tensor conv_transpose_batchnorm_mean_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    float eps
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = conv_weight.size(0);
    int D_out = (D_in + 2 * pad_d - kernel_size_d) / stride_d + 1;
    int H_out = (H_in + 2 * pad_h - kernel_size_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - kernel_size_w) / stride_w + 1;

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_batchnorm_mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        kernel_size_d, kernel_size_h, kernel_size_w,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_mean_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    int kernel_size_d,
    int kernel_size_h,
    int kernel_size_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    float eps
);
"""

# Load the CUDA extension
conv_bn_mean = load_inline(
    name='conv_bn_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        eps = self.batch_norm.eps
        
        conv_weight = self.conv_transpose.weight
        conv_bias = self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.tensor([])
        bn_weight = self.batch_norm.weight
        bn_bias = self.batch_norm.bias if self.batch_norm.bias is not None else torch.tensor([])
        
        return conv_bn_mean.conv_transpose_batchnorm_mean_cuda(
            x, conv_weight, conv_bias, bn_weight, bn_bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            eps
        )