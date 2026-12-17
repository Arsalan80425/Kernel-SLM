import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + bias + clamp + scale + clamp + divide
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* bias, float scaling_factor, float* output, 
                                 int N, int C_in, int H_in, int W_in, 
                                 int C_out, int H_out, int W_out, 
                                 int kernel_h, int kernel_w, 
                                 int stride_h, int stride_w, 
                                 int padding_h, int padding_w, 
                                 int output_padding_h, int output_padding_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose index into n, c_out, h_out, w_out
    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start positions
    int h_in_start = h_out * stride_h - padding_h - output_padding_h;
    int w_in_start = w_out * stride_w - padding_w - output_padding_w;

    // Calculate sum of input window elements
    float sum = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        int h_in = h_in_start + i;
        if (h_in < 0 || h_in >= H_in) continue;
        for (int j = 0; j < kernel_w; ++j) {
            int w_in = w_in_start + j;
            if (w_in < 0 || w_in >= W_in) continue;
            int input_idx = ((n * C_in + c_out) * H_in + h_in) * W_in + w_in;
            sum += input[input_idx];
        }
    }

    // Apply bias, scaling, and clamping
    float val = (sum + bias[c_out]) * scaling_factor;
    val = fmaxf(0.0f, fminf(val, 1.0f));
    val = fmaxf(0.0f, fminf(val / scaling_factor, 1.0f));
    
    output[idx] = val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, 
                             int kernel_h, int kernel_w, int stride_h, int stride_w, 
                             int padding_h, int padding_w, int output_padding_h, int output_padding_w) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(bias.dim() == 3, "Bias must be 3D");
    
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = bias.size(0);
    int H_out = input.size(2) * stride_h - 2 * padding_h + output_padding_h;
    int W_out = input.size(3) * stride_w - 2 * padding_w + output_padding_w;
    
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor, 
                             int kernel_h, int kernel_w, int stride_h, int stride_w, 
                             int padding_h, int padding_w, int output_padding_h, int output_padding_w);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        output_padding_h = self.conv_transpose.output_padding[0]
        output_padding_w = self.conv_transpose.output_padding[1]
        
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.scaling_factor,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_padding_h,
            output_padding_w
        )