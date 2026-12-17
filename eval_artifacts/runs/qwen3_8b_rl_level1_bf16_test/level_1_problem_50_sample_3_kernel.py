import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, float* output, const float* weight, const float* bias,
                              int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w,
                              int input_h, int input_w, int output_h, int output_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * output_h * output_w) return;

    int n = idx / (C_out * output_h * output_w);
    int remaining = idx % (C_out * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int h_in_start = h_out * stride_h - pad_h;
    int w_in_start = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= input_h) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= input_w) continue;
            int input_idx = ((n * C_in + c_in) * input_h + h_in) * input_w + w_in;
            int weight_idx = (c_out * C_in + c_in) * kernel_h * kernel_w + kh * kernel_w + kw;
            sum += input[input_idx] * weight[weight_idx];
        }
    }
    output[idx] = sum + bias[c_out];
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                           int kernel_h, int kernel_w, int stride_h, int stride_w,
                           int pad_h, int pad_w) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = weight.size(0);
    int kernel_size = kernel_h * kernel_w;
    
    int H_out = (H_in + 2 * pad_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - kernel_w) / stride_w + 1;
    
    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        H_in, W_in,
        H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                           int kernel_h, int kernel_w, int stride_h, int stride_w,
                           int pad_h, int pad_w);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
    
    def forward(self, x):
        return conv2d_extension.conv2d_cuda(
            x, 
            self.conv1.weight, 
            self.conv1.bias,
            11, 11, 
            4, 4,
            2, 2
        )