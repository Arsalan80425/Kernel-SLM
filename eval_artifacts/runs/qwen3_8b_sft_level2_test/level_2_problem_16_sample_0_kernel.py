import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTransposeTranspose + Mish + Add + Hardtanh + Scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_transpose_mish_add_hardtanh_scale_kernel(
    const float* input, const float* weight, const float* bias, const float* output_weight,
    float* output, int N, int C_in, int H_in, W_in, int C_out, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float add_value, float scale, int H_out, int W_out, int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    float sum = 0.0f;

    // Compute input indices for each weight in the kernel
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_out * stride_h - kh + padding_h - output_padding_h;
            int w_in = w_out * stride_w - kw + padding_w - output_padding_w;

            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx] * weight[c_out * C_in * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    sum += bias[c_out];
    float tanh_val = tanhf(sum);
    float sigmoid_val = 1.0f / (1.0f + expf(-sum));
    float mish = sum * tanh_val * sigmoid_val;

    float val = (mish + add_value) * scale;
    val = fmaxf(-1.0f, fminf(val, 1.0f));

    output[idx] = val;
}

torch::Tensor conv_transpose_mish_add_hardtanh_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor output_weight, int N, int C_in, int H_in, int W_in,
    int C_out, int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float add_value, float scale, int H_out, int W_out
) {
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    int total_elements = output.numel();

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_mish_add_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output_weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, kernel_h, kernel_w,
        stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w,
        add_value, scale, H_out, W_out, total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_mish_add_hardtanh_scale_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor output_weight, int N, int C_in, int H_in, int W_in,
    int C_out, int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float add_value, float scale, int H_out, int W_out
);
"""

# Compile and load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_mish_add_hardtanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]
        H_out = self.conv_transpose.output_size[0]
        W_out = self.conv_transpose.output_size[1]
        
        return conv_ext.conv_transpose_mish_add_hardtanh_scale_cuda(
            x, weight, bias, weight, x.size(0), x.size(1), x.size(2), x.size(3),
            self.conv_transpose.out_channels, kernel_h, kernel_w, stride_h, stride_w,
            padding_h, padding_w, output_padding_h, output_padding_w, self.add_value,
            self.scale, H_out, W_out
        )