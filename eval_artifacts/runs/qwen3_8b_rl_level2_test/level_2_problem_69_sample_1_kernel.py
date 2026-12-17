import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + HardSwish + ReLU
source = """
#include <torch/extension.h>

__global__ void fused_conv_hardswish_relu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int pad_h, int pad_w,
    int dilation_h, int dilation_w, int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window start positions
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int c_in_group = c_out * groups + g;
        int c_in_offset = c_in_group * C_in / groups;
        
        for (int i = 0; i < kernel_h; ++i) {
            int h_in = h_start + i * dilation_h;
            if (h_in < 0 || h_in >= H_in) continue;
            
            for (int j = 0; j < kernel_w; ++j) {
                int w_in = w_start + j * dilation_w;
                if (w_in < 0 || w_in >= W_in) continue;
                
                int input_idx = 
                    n * C_in * H_in * W_in +
                    c_in_offset * H_in * W_in +
                    h_in * W_in +
                    w_in;
                
                sum += input[input_idx] * weight[
                    g * (C_in / groups) * kernel_h * kernel_w +
                    c_in_offset % (C_in / groups) * kernel_h * kernel_w +
                    i * kernel_w +
                    j
                ];
            }
        }
    }

    float val = sum + bias[c_out];
    val = fmaxf(0.0f, fminf(val, 6.0f)) * (val + 3.0f) / 6.0f;
    output[idx] = val;
}

torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, int dilation_h, int dilation_w, int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = weight.size(0);
    int H_out = (H_in + 2 * pad_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;
    
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_hardswish_relu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w,
        groups
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_hardswish_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, int dilation_h, int dilation_w, int groups
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_hardswish_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_hardswish_relu_cuda(
            x, 
            self.conv.weight, 
            self.conv.bias,
            self.conv.kernel_size[0], 
            self.conv.kernel_size[1],
            self.conv.stride[0], 
            self.conv.stride[1],
            self.conv.padding[0], 
            self.conv.padding[1],
            self.conv.dilation[0], 
            self.conv.dilation[1],
            self.conv.groups
        )