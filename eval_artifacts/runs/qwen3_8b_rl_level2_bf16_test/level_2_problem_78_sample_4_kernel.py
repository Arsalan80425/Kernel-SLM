import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for ConvTranspose3d + MaxPool3d + Sum
source = """
#include <torch/extension.h>

__global__ void fused_kernel(const float* input, float* output, 
                            int batch_size, int in_channels, int D_in, int H_in, int W_in,
                            int out_channels, int kernel_d, int kernel_h, int kernel_w,
                            int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w,
                            int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Decompose index into 5D output coordinates
    int n = idx / (out_channels * D_out * H_out * W_out);
    int remainder = idx % (out_channels * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input spatial window for conv transpose
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    // Find max in input window (with padding)
    float max_val = -INFINITY;
    for (int d = d_in_start; d < d_in_start + kernel_d; ++d) {
        for (int h = h_in_start; h < h_in_start + kernel_h; ++h) {
            for (int w = w_in_start; w < w_in_start + kernel_w; ++w) {
                if (d >= 0 && d < D_in && h >= 0 && h < H_in && w >= 0 && w < W_in) {
                    int input_idx = n * in_channels * D_in * H_in * W_in + 
                                   c_out * D_in * H_in * W_in + 
                                   d * H_in * W_in + 
                                   h * W_in + 
                                   w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    // Apply second maxpool (3x3x3)
    float max2_val = -INFINITY;
    for (int d = d_out * 2; d < d_out * 2 + 3; ++d) {
        for (int h = h_out * 2; h < h_out * 2 + 3; ++h) {
            for (int w = w_out * 2; w < w_out * 2 + 3; ++w) {
                if (d < D_out && h < H_out && w < W_out) {
                    int input_idx = n * out_channels * D_out * H_out * W_out + 
                                   c_out * D_out * H_out * W_out + 
                                   d * H_out * W_out + 
                                   h * W_out + 
                                   w;
                    max2_val = fmaxf(max2_val, output[input_idx]);
                }
            }
        }
    }

    // Sum over channels
    float sum_val = 0.0f;
    for (int c = 0; c < out_channels; ++c) {
        int input_idx = n * out_channels * D_out * H_out * W_out + 
                       c * D_out * H_out * W_out + 
                       d_out * H_out * W_out + 
                       h_out * W_out + 
                       w_out;
        sum_val += output[input_idx];
    }

    // Write final result
    int output_idx = n * out_channels * D_out * H_out * W_out + 
                   c_out * D_out * H_out * W_out + 
                   d_out * H_out * W_out + 
                   h_out * W_out + 
                   w_out;
    output[output_idx] = sum_val;
}

torch::Tensor fused_op(torch::Tensor input, int in_channels, int out_channels, 
                      int kernel_d, int kernel_h, int kernel_w, 
                      int stride_d, int stride_h, int stride_w, 
                      int padding_d, int padding_h, int padding_w) {
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Compute output dimensions for conv transpose
    int D_out = (D_in - 1) * stride_d + kernel_d - 2 * padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w;

    auto output = torch::empty({input.size(0), out_channels, D_out, H_out, W_out}, input.options());
    int total_elements = input.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0),
        in_channels,
        D_in,
        H_in,
        W_in,
        out_channels,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        D_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, int in_channels, int out_channels, 
                      int kernel_d, int kernel_h, int kernel_w, 
                      int stride_d, int stride_h, int stride_w, 
                      int padding_d, int padding_h, int padding_w);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        # Extract parameters from conv_transpose
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        
        # Get input tensor for fused operation
        input_tensor = x
        
        # Execute fused kernel
        output = fused_ops.fused_op(
            input_tensor,
            self.conv_transpose.in_channels,
            self.conv_transpose.out_channels,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2]
        )
        
        return output