import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    bool has_bias, const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window bounds
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;
    
    float sum = 0.0f;
    
    // Iterate over kernel window
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;
        
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;
            
            // Calculate input channel index
            int c_in = c_out / kernel_h * kernel_w + kh * kernel_w + kw;
            if (c_in >= C_in) continue;
            
            // Get input value and apply bias if present
            float val = input[((n * C_in + c_in) * H_in + h_in) * W_in + w_in];
            sum += val;
            
            if (has_bias) {
                sum += bias[c_out];
            }
        }
    }
    
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    bool has_bias, torch::Tensor bias
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = has_bias ? bias.size(0) : 0;
    int H_out = (H_in + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w,
        has_bias, bias.data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
conv_transpose_ext = load_inline(
    name='conv_transpose_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        pad_h, pad_w = self.conv_transpose2d.padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        
        has_bias = self.conv_transpose2d.bias is not None
        bias = self.conv_transpose2d.bias if has_bias else torch.empty(0)
        
        return conv_transpose_ext.conv_transpose2d_cuda(
            x,
            kernel_h, kernel_w,
            stride_h, stride_w,
            pad_h, pad_w,
            dilation_h, dilation_w,
            has_bias,
            bias
        )