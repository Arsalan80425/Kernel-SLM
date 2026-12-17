import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_mish_add_hardtanh_scale_kernel(
    const float* input,
    float* output,
    float add_value,
    float scale,
    int B,
    int C_in,
    int H_in,
    int W_in,
    int C_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window indices
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in +
                               c_out * H_in * W_in +
                               h_in * W_in +
                               w_in;
                sum += input[input_idx];
            }
        }
    }

    float x = sum * scale;
    float softplus = log1pf(expf(x));
    float mish = x * tanhf(softplus);
    float val = mish + add_value;
    val = fmaxf(fminf(val, 1.0f), -1.0f);
    output[idx] = val;
}

torch::Tensor fused_conv_mish_add_hardtanh_scale_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    float add_value,
    float scale
) {
    auto input_sizes = input.sizes();
    int B = input_sizes[0];
    int C_in = input_sizes[1];
    int H_in = input_sizes[2];
    int W_in = input_sizes[3];

    int C_out = C_in;
    int H_out = (H_in + 2 * padding - output_padding) / stride + output_padding;
    int W_out = (W_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());
    
    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_mish_add_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        add_value,
        scale,
        B,
        C_in,
        H_in,
        W_in,
        C_out,
        H_out,
        W_out,
        kernel_size,
        stride,
        padding,
        output_padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_mish_add_hardtanh_scale_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    float add_value,
    float scale
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_mish_add_hardtanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        return fused_ops.fused_conv_mish_add_hardtanh_scale_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.add_value,
            self.scale
        )