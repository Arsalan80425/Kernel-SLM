```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_avg_pool_conv_transpose_clamp_softmax_scale_kernel(
    const float* input,
    float* output,
    const float* scale,
    int B,
    int C,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int pool_kernel_size,
    float clamp_min,
    float clamp_max,
    int D_out_total,
    int H_out_total,
    int W_out_total
) {
    int batch = blockIdx.x;
    int channel = blockIdx.y;
    int tid = threadIdx.x;

    int total_spatial = D_out_total * H_out_total * W_out_total;

    // Compute average pooling
    float sum = 0.0f;
    for (int d = 0; d < D_out; ++d) {
        int start_d = d * stride - padding;
        int end_d = start_d + kernel_size;
        for (int h = 0; h < H_out; ++h) {
            int start_h = h * stride - padding;
            int end_h = start_h + kernel_size;
            for (int w = 0; w < W_out; ++w) {
                int start_w = w * stride - padding;
                int end_w = start_w + kernel_size;
                if (start_d >= 0 && end_d <= D_in && start_h >= 0 && end_h <= H_in && start_w >= 0 && end_w <= W_in) {
                    int input_d = start_d + (end_d - start_d) / 2;
                    int input_h = start_h + (end_h - start_h) / 2;
                    int input_w = start_w + (end_w - start_w) / 2;
                    sum += input[batch * C * D_in * H_in * W_in + channel * D_in * H_in * W_in + input_d * H_in * W_in + input_h * W_in + input_w];
                }
            }
        }
    }
    float avg = sum / (pool_kernel_size * pool_kernel_size * pool_kernel_size);

    // Compute conv transpose
    float conv_transpose_val = avg;
    for (int d = 0; d < D_out; ++d) {
        int start_d = d * stride - padding + output_padding;
        int end_d = start_d + kernel_size;
        for (int h = 0; h < H_out; ++h) {
            int start_h = h * stride - padding + output_padding;
            int end_h = start_h + kernel_size;
            for (int w = 0; w < W_out; ++w) {
                int start_w = w * stride - padding + output_padding;
                int end_w = start_w + kernel_size;
                if (start_d >= 0 && end_d <= D_in && start_h >= 0 && end_h <= H_in && start_w >= 0 && end_w <= W_in) {
                    int input_d = start_d + (end_d - start_d) / 2;
                    int input_h = start_h + (end_h - start_h) / 2;
                    int input_w = start_w + (end_w - start_w) / 2;
                    conv_transpose_val = fmaxf(clamp_min, fminf(conv_transpose_val, clamp_max));
                    output[batch * C * D_out_total * H_out_total * W_out_total + channel * D_out_total * H_out_total * W_out_total + d * H_out_total * W_out_total + h * W_out_total + w] = conv_transpose_val;
                }
            }
        }
    }

    // Compute softmax and scaling
    float sum_spatial = 0.0f;
    for (int i = tid; i < total_spatial; i += blockDim.x) {
        int d = i / (H_out_total * W_out_total);
        int remaining = i % (H_out_total * W_out_total);
        int h = remaining / W_out_total;
        int w = remaining % W_out_total;
        sum_spatial += output[batch * C * D_out_total * H_out_total * W_out_total + channel * D_out_total * H_out_total * W_out_total + d * H_out_total * W_out_total + h * W_out_total + w];
    }

    __shared__ float shared_sum[256];
    shared_sum[tid] = sum_spatial;
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        sum_spatial = shared_sum[0];
    }

    __syncthreads();

    for (int i = tid; i < total_spatial; i += blockDim.x) {
        int d = i / (H_out_total * W_out_total);
        int remaining = i % (H_out_total * W_out_total);
        int h = remaining / W_out_total;
        int w = remaining % W_out_total;
        float val = output[batch * C * D_out_total * H_out_total * W_out_total + channel * D_out_total * H_out_total * W_out_total + d * H_out_total * W_out_total + h * W_out_total + w];
        output[...] = val / sum_spatial * scale[channel];
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int pool_kernel_size, float clamp_min, float clamp_max, torch::Tensor scale) {
    int B = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({B, C, D_out, H_out, W_out}, input.options());

    int D_out_total = D_out * H_out * W_out;
    int H_out_total = H_out * W_out;
    int W_out_total = W_out;

    dim3 grid(B, C);
    dim3 block(256);

    fused_avg_pool_conv_transpose_clamp_softmax_scale_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scale.data_ptr<float>(),
        B,
        C,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out,
        kernel_size,
        stride,
        padding,
        output_padding,
        pool_kernel_size,
        clamp_min,
        clamp_max,
        D_out_total,
        H_out_total,
        W_out_total
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int pool_kernel_size, float clamp_min, float clamp_max, torch::Tensor scale);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min