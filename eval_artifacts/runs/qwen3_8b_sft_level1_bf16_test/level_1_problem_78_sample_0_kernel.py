import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices
    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;
    
    float sum = 0.0f;
    
    for (int ch = 0; ch < C_in; ++ch) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;
                
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C_in * H_in * W_in + 
                                   ch * H_in * W_in + 
                                   h_in * W_in + 
                                   w_in;
                    sum += input[input_idx] * weight[ch * kernel_h * kernel_w + kh * kernel_w + kw];
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    int output_idx = n * C_out * H_out * W_out + 
                   c_out * H_out * W_out + 
                   h_out * W_out + 
                   w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w
) {
    auto output = torch::empty({input.size(0), weight.size(0), input.size(2) * stride_h - 2 * pad_h, input.size(3) * stride_w - 2 * pad_w}, input.options());
    
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_out = input.size(2) * stride_h - 2 * pad_h;
    int W_out = input.size(3) * stride_w - 2 * pad_w;

    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w);
"""

# Load the CUDA extension
conv_transpose2d_cuda = load_inline(
    name='conv_transpose2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_cuda.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.kernel_size[1],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1]
        )