import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                              int N, int C_in, int H_in, int W_in, 
                              int C_out, int H_out, int W_out,
                              int kernel_h, int kernel_w, 
                              int stride_h, int stride_w,
                              int padding_h, int padding_w,
                              int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input window indices
    int c_in = c_out * C_in / C_out;
    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int ch = 0; ch < C_in / groups; ++ch) {
        for (int i = 0; i < kernel_h; ++i) {
            int h_in = start_h + i;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int j = 0; j < kernel_w; ++j) {
                int w_in = start_w + j;
                if (w_in < 0 || w_in >= W_in) continue;
                int input_idx = n * C_in * H_in * W_in + 
                               (c_in + ch) * H_in * W_in + 
                               h_in * W_in + 
                               w_in;
                sum += input[input_idx] * weight[(c_out * C_in / C_out) * 
                                                  (kernel_h * kernel_w) + 
                                                  ch * kernel_h * kernel_w + 
                                                  i * kernel_w + j];
            }
        }
    }

    // Apply bias and activation
    sum += bias[c_out];
    output[idx] = sum > 0 ? sum : 0.0f;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          int stride_h, int stride_w, int padding_h, int padding_w, int groups) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    
    int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int num_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          int stride_h, int stride_w, int padding_h, int padding_w, int groups);
"""

# Load the CUDA extension
conv2d_cuda = load_inline(
    name='conv2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
    
    def forward(self, x):
        return conv2d_cuda.conv2d_cuda(
            x,
            self.conv1.weight,
            self.conv1.bias,
            self.conv1.stride[0],
            self.conv1.stride[1],
            self.conv1.padding[0],
            self.conv1.padding[1],
            self.conv1.groups
        )