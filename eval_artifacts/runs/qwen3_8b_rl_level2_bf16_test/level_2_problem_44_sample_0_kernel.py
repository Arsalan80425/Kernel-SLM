import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void conv_transpose_multiply_avg_pool_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int B, int C, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float multiplier) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    // Calculate output indices
    int b = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window bounds
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;
    int h_end = h_start + kernel_h;
    int w_end = w_start + kernel_w;

    // Clamp window bounds
    h_start = max(h_start, 0);
    w_start = max(w_start, 0);
    h_end = min(h_end, H_in);
    w_end = min(w_end, W_in);

    // Calculate output window size
    int h_size = h_end - h_start;
    int w_size = w_end - w_start;

    // Initialize sum
    float sum = 0.0f;

    // Iterate over input window
    for (int h = h_start; h < h_end; h++) {
        for (int w = w_start; w < w_end; w++) {
            int input_c = c_out / stride_h * stride_w + (h - h_start) * stride_h + (w - w_start);
            if (input_c >= 0 && input_c < C) {
                sum += input[input_c * H_in * W_in + h * W_in + w];
            }
        }
    }

    // Apply bias and multiplier
    sum = sum * weight[c_out] * bias[c_out] * multiplier;

    // First average pooling
    int h_pool_start = h_out * stride_h - padding_h;
    int w_pool_start = w_out * stride_w - padding_w;
    int h_pool_end = h_pool_start + kernel_h;
    int w_pool_end = w_pool_start + kernel_w;

    h_pool_start = max(h_pool_start, 0);
    w_pool_start = max(w_pool_start, 0);
    h_pool_end = min(h_pool_end, H_in);
    w_pool_end = min(w_pool_end, W_in);

    float avg1 = sum / ((h_pool_end - h_pool_start) * (w_pool_end - w_pool_start));

    // Second average pooling
    int h_avg_start = h_out * stride_h - padding_h;
    int w_avg_start = w_out * stride_w - padding_w;
    int h_avg_end = h_avg_start + kernel_h;
    int w_avg_end = w_avg_start + kernel_w;

    h_avg_start = max(h_avg_start, 0);
    w_avg_start = max(w_avg_start, 0);
    h_avg_end = min(h_avg_end, H_in);
    w_avg_end = min(w_avg_end, W_in);

    float avg2 = avg1 / ((h_avg_end - h_avg_start) * (w_avg_end - w_avg_start));

    output[idx] = avg2;
}

torch::Tensor conv_transpose_multiply_avg_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float multiplier) {

    int B = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);

    int H_out = (H_in - padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in - padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({B, C_out, 1, 1}, input.options());

    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_multiply_avg_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w, stride_h, stride_w,
        padding_h, padding_w, output_padding_h, output_padding_w,
        multiplier
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_multiply_avg_pool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int output_padding_h, int output_padding_w,
    float multiplier);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_multiply_avg_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]

        return fused_ops.conv_transpose_multiply_avg_pool_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            kernel_h, kernel_w, stride_h, stride_w,
            padding_h, padding_w, output_padding_h, output_padding_w,
            self.multiplier
        )