```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for conv_transpose, scale, maxpool, avgpool, and clamp
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_scale_maxpool_avgpool_clamp_kernel(
    const float* input,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float scale,
    int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
    int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w,
    int maxpool_padding_d, int maxpool_padding_h, int maxpool_padding_w,
    int grid_size,
    int output_size,
    int input_stride_n, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_d, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Compute input indices for conv_transpose
    int d_in = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        int d_in_curr = d_in + kd;
        if (d_in_curr < 0 || d_in_curr >= D_in) continue;

        for (int kh = 0; kh < kernel_size_h; ++kh) {
            int h_in_curr = h_in_start + kh;
            if (h_in_curr < 0 || h_in_curr >= H_in) continue;

            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int w_in_curr = w_in_start + kw;
                if (w_in_curr < 0 || w_in_curr >= W_in) continue;

                int input_idx = n * input_stride_n +
                                c_out * input_stride_c +
                                d_in_curr * input_stride_d +
                                h_in_curr * input_stride_h +
                                w_in_curr * input_stride_w;
                sum += input[input_idx] * scale;
            }
        }
    }

    // Apply maxpool
    int maxpool_d_start = d_out * maxpool_stride_d - maxpool_padding_d;
    int maxpool_h_start = h_out * maxpool_stride_h - maxpool_padding_h;
    int maxpool_w_start = w_out * maxpool_stride_w - maxpool_padding_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < maxpool_kernel_d; ++kd) {
        int d_in_curr = maxpool_d_start + kd;
        if (d_in_curr < 0 || d_in_curr >= D_out) continue;

        for (int kh = 0; kh < maxpool_kernel_h; ++kh) {
            int h_in_curr = maxpool_h_start + kh;
            if (h_in_curr < 0 || h_in_curr >= H_out) continue;

            for (int kw = 0; kw < maxpool_kernel_w; ++kw) {
                int w_in_curr = maxpool_w_start + kw;
                if (w_in_curr < 0 || w_in_curr >= W_out) continue;

                int input_idx = n * input_stride_n +
                                c_out * input_stride_c +
                                d_in_curr * input_stride_d +
                                h_in_curr * input_stride_h +
                                w_in_curr * input_stride_w;
                max_val = fmaxf(max_val, input[input_idx] * scale);
            }
        }
    }

    // Apply global avgpool (1x1x1)
    sum = max_val;
    float avg = sum / 1.0f;

    // Clamp
    avg = fmaxf(avg, 0.0f);
    avg = fminf(avg, 1.0f);

    int output_idx = n * output_stride_n +
                     c_out * output_stride_c +
                     d_out * output_stride_d +
                     h_out * output_stride_h +
                     w_out * output_stride_w;
    output[output_idx] = avg;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size_d, int kernel_size_h, int kernel_size_w,
                             int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                             float scale, int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
                             int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w,
                             int maxpool_padding_d, int maxpool_padding_h, int maxpool_padding_w) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = C;
    int D_out = (D_in - 1) * stride_d + kernel_size_d - 2 * padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_size_h - 2 * padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_size_w - 2 * padding_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int grid_size = output.numel();
    int block_size = 256;

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_d = input.stride(2);
    int input_stride_h = input.stride(3);
    int input_stride_w = input.stride(4);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_d = output.stride(2);
    int output_stride_h = output.stride(3);
    int output_stride_w = output.stride(4);

    fused_conv_transpose_scale_maxpool_avgpool_clamp_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        scale,
        maxpool_kernel_d, maxpool_kernel_h, maxpool_kernel_w,
        maxpool_stride_d, maxpool_stride_h, maxpool_stride_w,
        maxpool_padding_d, maxpool_padding_h, maxpool_padding_w,
        grid_size,
        output.numel(),
        input_stride_n, input_stride_c, input_stride_d, input_stride_h, input_stride_w,
        output_stride_n, output_stride_c, output_stride_d, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size_d, int kernel_size_h, int kernel_size_w,
                             int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                             float scale, int maxpool_kernel_d, int maxpool_kernel_h, int maxpool_kernel_w,
                             int maxpool_stride_d, int maxpool_stride_h, int maxpool_stride_w,
                             int maxpool_padding_d, int maxpool_padding_h, int maxpool_padding_w);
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
    def __init__(self,