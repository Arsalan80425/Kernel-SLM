import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int B, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int weight_h, int weight_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * H_out * W_out) return;

    // Decompose idx into n, c_out, h_out, w_out
    int n = idx / (C_out * H_out * W_out);
    int rem = idx % (C_out * H_out * W_out);
    int c_out = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window coordinates
    int start_h = h_out * stride_h - pad_h;
    int start_w = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = start_h + kh * dilation_h;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = start_w + kw * dilation_w;
                if (w_in < 0 || w_in >= W_in) continue;

                // Calculate weight indices
                int weight_idx = c_in * weight_h * weight_w + 
                                 kh * weight_w + 
                                 kw;
                
                // Calculate input indices
                int input_idx = n * C_in * H_in * W_in + 
                                c_in * H_in * W_in + 
                                h_in * W_in + 
                                w_in;
                
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, 
                          int stride_h, int stride_w,
                          int pad_h, int pad_w,
                          int dilation_h, int dilation_w) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    
    int H_out = (H_in + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    
    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());
    
    int total_elements = B * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w,
        kernel_h, kernel_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, 
                          int stride_h, int stride_w,
                          int pad_h, int pad_w,
                          int dilation_h, int dilation_w);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_extension.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )