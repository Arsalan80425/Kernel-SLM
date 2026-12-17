```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_leaky_relu_mult_kernel(
    const float* input, const float* weight, float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        for (int kd = 0; kd < kernel_size; ++kd) {
            int d_in = d_in_start + kd;
            if (d_in < 0 || d_in >= D_in) continue;
            for (int kh = 0; kh < kernel_size; ++kh) {
                int h_in = h_in_start + kh;
                if (h_in < 0 || h_in >= H_in) continue;
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int w_in = w_in_start + kw;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * C * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    int weight_idx = c_in * C_out * kernel_size * kernel_size * kernel_size +
                                     c_out * kernel_size * kernel_size * kernel_size +
                                     kd * kernel_size * kernel_size +
                                     kh * kernel_size +
                                     kw;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    // Apply operations
    float val = sum * 0.2f + sum;
    val *= self.multiplier[c_out];
    val = val * 0.2f + val;

    output[idx] = val;
}

__global__ void max_pool3d_leaky_relu_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_size, int stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    // Calculate input indices
    int n = idx / (C * D * H * W);
    int c = (idx / (D * H * W)) % C;
    int d = (idx / (H * W)) % D;
    int h = (idx / W) % H;
    int w = idx % W;

    int start_d = d * stride;
    int start_h = h * stride;
    int start_w = w * stride;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d_in = start_d + kd;
        if (d_in >= D) break;
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = start_h + kh;
            if (h_in >= H) break;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = start_w + kw;
                if (w_in >= W) break;

                int input_idx = n * C * D * H * W +
                                c * D * H * W +
                                d_in * H * W +
                                h_in * W +
                                w_in;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float pool_val = max_val;
    pool_val = pool_val * 0.2f + pool_val;

    output[idx] = pool_val;
}

torch::Tensor conv_transpose_leaky_relu_mult_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor self_multipler,
    int kernel_size, int stride, int padding, int output_padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in - 1) * stride + output_padding * 2 + kernel_size - 2 * padding;
    int H_out = (H_in - 1) * stride + output_padding * 2 + kernel_size - 2 * padding;
    int W_out = (W_in - 1) * stride + output_padding * 2 + kernel_size - 2 * padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_leaky_relu_mult_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, output_padding
    );

    return output;
}

torch::Tensor max_pool3d_leaky_relu_cuda(
    torch::Tensor input, int kernel_size, int stride
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_D = (D - kernel_size) / stride + 1;
    int output_H = (H - kernel_size) / stride + 1;
    int output_W = (W - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, output_D, output_H, output_W}, input.options());

    int total_elements = N * C * output_D * output_H * output_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    max_pool3d_leaky_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_leaky_relu_mult_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor self_multiplier,
    int kernel_size, int stride, int padding, int output_padding
);
torch::Tensor max_pool3d_leaky_relu_cuda(
    torch::Tensor input, int kernel_size, int stride
);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_leaky_relu_mult_cuda', 'max_pool3d_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding