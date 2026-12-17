import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D transposed convolution, sum, and layer normalization
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_conv_transpose_sum_layer_norm_kernel(
    const float* input, float* output,
    const float* weight, int weight_stride,
    int in_channels, int out_channels,
    int input_depth, int input_height, int input_width,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float eps, int B, int C, int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * D_out * H_out * W_out) return;

    // Decompose index into batch, channel, spatial dimensions
    int b = idx / (C * D_out * H_out * W_out);
    int remaining = idx % (C * D_out * H_out * W_out);
    int c = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input spatial dimensions using transposed conv formula
    int d_in = (d_out - 1) * stride_d - 2 * padding_d + kernel_size_d - output_padding_d;
    int h_in = (h_out - 1) * stride_h - 2 * padding_h + kernel_size_h - output_padding_h;
    int w_in = (w_out - 1) * stride_w - 2 * padding_w + kernel_size_w - output_padding_w;

    // Initialize sum
    float sum = 0.0f;

    // Iterate over all input channels
    for (int in_c = 0; in_c < in_channels; ++in_c) {
        // Calculate input window coordinates
        int d_start = padding_d + (d_out - 1) * stride_d;
        int h_start = padding_h + (h_out - 1) * stride_h;
        int w_start = padding_w + (w_out - 1) * stride_w;
        int d_end = d_start + kernel_size_d;
        int h_end = h_start + kernel_size_h;
        int w_end = w_start + kernel_size_w;

        // Iterate over output window
        for (int dd = d_start; dd < d_end; ++dd) {
            for (int hh = h_start; hh < h_end; ++hh) {
                for (int ww = w_start; ww < w_end; ++ww) {
                    if (dd < d_in && hh < h_in && ww < w_in) {
                        int input_idx = ((b * in_channels + in_c) * input_depth + dd) * input_height * input_width +
                                        hh * input_width + ww;
                        sum += input[input_idx];
                    }
                }
            }
        }
    }

    // Apply sum and layer normalization
    float mean = sum / (in_channels * d_in * h_in * w_in);
    float inv_std = rsqrtf(sum / (in_channels * d_in * h_in * w_in) + eps);
    output[idx] = (sum + weight[c * weight_stride]) * inv_std;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float eps, int in_channels, int out_channels
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 1, "Weight must be 1D");
    TORCH_CHECK(weight.size(0) == out_channels, "Weight size mismatch");

    int batch_size = input.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    // Calculate output spatial dimensions
    int d_out = (input_depth - 1) * stride_d - 2 * padding_d + kernel_size_d - output_padding_d;
    int h_out = (input_height - 1) * stride_h - 2 * padding_h + kernel_size_h - output_padding_h;
    int w_out = (input_width - 1) * stride_w - 2 * padding_w + kernel_size_w - output_padding_w;

    torch::Tensor output = torch::empty({batch_size, out_channels, d_out, h_out, w_out}, input.options());

    int total_elements = batch_size * out_channels * d_out * h_out * w_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_sum_layer_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        weight.stride(0),
        in_channels,
        out_channels,
        input_depth,
        input_height,
        input_width,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        eps,
        batch_size,
        out_channels,
        d_out,
        h_out,
        w_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float eps, int in_channels, int out_channels
);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        output_padding = self.conv_transpose.output_padding
        eps = self.norm.eps
        in_channels = self.conv_transpose.in_channels
        out_channels = self.conv_transpose.out_channels

        x = fused_ops.fused_ops_cuda(
            x,
            self.sum_weight,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2],
            output_padding[0], output_padding[1], output_padding[2],
            eps,
            in_channels,
            out_channels
        )
        
        x = self.avg_pool(x)
        x = torch::gelu_cuda(x)
        return x