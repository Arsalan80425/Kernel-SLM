```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose3d + LeakyReLU + Mul + LeakyReLU + MaxPool3d
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_leaky_mul_leaky_maxpool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* multiplier,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int output_padding_d,
    int output_padding_h,
    int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input indices using ConvTranspose3d formula
    int d_in_start = d_out * stride_d - output_padding_d;
    int h_in_start = h_out * stride_h - output_padding_h;
    int w_in_start = w_out * stride_w - output_padding_w;

    // Apply padding
    d_in_start = max(d_in_start, padding_d);
    h_in_start = max(h_in_start, padding_h);
    w_in_start = max(w_in_start, padding_w);

    // Determine input window dimensions
    int d_in_size = min(d_in_start + kernel_d, D_in + output_padding_d) - d_in_start;
    int h_in_size = min(h_in_start + kernel_h, H_in + output_padding_h) - h_in_start;
    int w_in_size = min(w_in_start + kernel_w, W_in + output_padding_w) - w_in_start;

    float sum = 0.0f;
    for (int kd = 0; kd < d_in_size; ++kd) {
        for (int kh = 0; kh < h_in_size; ++kh) {
            for (int kw = 0; kw < w_in_size; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;

                int input_idx = n * C_in * D_in * H_in * W_in +
                               (c_out * kernel_d * kernel_h * kernel_w + 
                                kd * kernel_h * kernel_w + 
                                kh * kernel_w + 
                                kw) * D_in * H_in * W_in +
                               d_in * H_in * W_in +
                               h_in * W_in +
                               w_in;

                sum += input[input_idx] * weight[kd * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    float conv_out = sum / (d_in_size * h_in_size * w_in_size) + bias[c_out];

    // First LeakyReLU
    float leaky1 = (conv_out >= 0) ? conv_out : 0.2f * conv_out;

    // Multiply by multiplier (per-channel)
    float mul = leaky1 * multiplier[c_out];

    // Second LeakyReLU
    float leaky2 = (mul >= 0) ? mul : 0.2f * mul;

    // MaxPool3d
    int d_out_start = d_out * stride_d - output_padding_d;
    int h_out_start = h_out * stride_h - output_padding_h;
    int w_out_start = w_out * stride_w - output_padding_w;

    d_out_start = max(d_out_start, padding_d);
    h_out_start = max(h_out_start, padding_h);
    w_out_start = max(w_out_start, padding_w);

    int d_out_size = min(d_out_start + kernel_d, D_out + output_padding_d) - d_out_start;
    int h_out_size = min(h_out_start + kernel_h, H_out + output_padding_h) - h_out_start;
    int w_out_size = min(w_out_start + kernel_w, W_out + output_padding_w) - w_out_start;

    float max_val = -INFINITY;
    for (int kd = 0; kd < d_out_size; ++kd) {
        for (int kh = 0; kh < h_out_size; ++kh) {
            for (int kw = 0; kw < w_out_size; ++kw) {
                int d = d_out_start + kd;
                int h = h_out_start + kh;
                int w = w_out_start + kw;

                int output_idx = n * C_out * D_out * H_out * W_out +
                                 c_out * D_out * H_out * W_out +
                                 d * H_out * W_out +
                                 h * W_out +
                                 w;

                max_val = fmaxf(max_val, leaky2[output_idx]);
            }
        }
    }

    output[idx] = max_val;
}

torch::Tensor fused_conv_transpose_leaky_mul_leaky_maxpool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor multiplier,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C_in, D, H, W)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (C_out, C_in, D, H, W)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");
    TORCH_CHECK(multiplier.dim() == 4, "Multiplier must be 4D (C_out, 1, 1, 1)");
    
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    
    int C_out = weight.size(0);
    int D_kernel = weight.size(2);
    int H_kernel = weight.size(3);
    int W_kernel = weight.size(4);
    
    int D_out = (D_in - padding - output_padding) * stride + D_kernel;
    int H_out = (H_in - padding - output_padding) * stride + H_kernel;
    int W_out = (W_in - padding - output_padding) * stride + W_kernel;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_leaky_mul_leaky_maxpool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        D_kernel, H_kernel, W_kernel,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_leaky_mul_leaky_maxpool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor multiplier,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_leaky_mul_leaky_maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn