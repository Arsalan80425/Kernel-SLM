import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused ConvTranspose3d + ReLU + GroupNorm CUDA kernels
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

__global__ void conv_transpose_relu_kernel(const float* input, float* output, 
                                          int N, int C_in, int C_out, 
                                          int D_in, int H_in, int W_in,
                                          int D_out, int H_out, int W_out,
                                          int kernel_size, int stride, int padding) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * D_out * H_out * W_out;
    if (index >= total_elements) return;

    // Decompose index into N, C_out, D_out, H_out, W_out
    int n = index / (C_out * D_out * H_out * W_out);
    int rem = index % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input spatial dimensions
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    
    // Find valid input window
    int valid_d = 0;
    int valid_h = 0;
    int valid_w = 0;
    for(int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd;
        if(d_in >= 0 && d_in < D_in) valid_d++;
    }
    for(int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        if(h_in >= 0 && h_in < H_in) valid_h++;
    }
    for(int kw = 0; kw < kernel_size; ++kw) {
        int w_in = w_in_start + kw;
        if(w_in >= 0 && w_in < W_in) valid_w++;
    }

    // Calculate sum
    float sum = 0.0f;
    for(int kd = 0; kd < kernel_size; ++kd) {
        int d_in = d_in_start + kd;
        if(d_in < 0 || d_in >= D_in) continue;
        for(int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_in_start + kh;
            if(h_in < 0 || h_in >= H_in) continue;
            for(int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_in_start + kw;
                if(w_in < 0 || w_in >= W_in) continue;
                int c_in = valid_d * valid_h * valid_w;
                sum += input[n * C_in * D_in * H_in * W_out + 
                           c_in * D_in * H_in * W_out + 
                           d_in * H_in * W_out + 
                           h_in * W_out + 
                           w_out];
            }
        }
    }
    
    // Apply ReLU and output
    output[index] = fmaxf(0.0f, sum / (valid_d * valid_h * valid_w));
}

__global__ void group_norm_kernel(const float* input, float* output,
                                  int N, int C, int D, int H, int W,
                                  int G, float eps) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;
    if (index >= total_elements) return;

    // Decompose index into N, C, D, H, W
    int n = index / (C * D * H * W);
    int rem = index % (C * D * H * W);
    int c = rem / (D * H * W);
    rem %= (D * H * W);
    int d = rem / (H * W);
    rem %= (H * W);
    int h = rem / W;
    int w = rem % W;

    // Find group
    int group = (c / G) * G + (c % G);
    int group_size = C / G;

    // Compute mean and variance
    float sum = 0.0f, sum_sq = 0.0f;
    for(int i = 0; i < group_size; ++i) {
        int c_i = group + i;
        int idx = n * C * D * H * W + c_i * D * H * W + d * H * W + h * W + w;
        sum += input[idx];
        sum_sq += input[idx] * input[idx];
    }
    float mean = sum / group_size;
    float var = (sum_sq / group_size) - (mean * mean);

    // Normalize and write output
    int c_out = group + (c % G);
    int idx = n * C * D * H * W + c_out * D * H * W + d * H * W + h * W + w;
    output[idx] = (input[idx] - mean) / sqrtf(var + eps);
}

torch::Tensor conv_transpose_relu_cuda(torch::Tensor input, int kernel_size, 
                                      int stride, int padding, 
                                      int out_channels) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2*padding - kernel_size)/stride + 1;
    int H_out = (H_in + 2*padding - kernel_size)/stride + 1;
    int W_out = (W_in + 2*padding - kernel_size)/stride + 1;

    auto output = torch::empty({N, out_channels, D_out, H_out, W_out}, input.options());
    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, out_channels, D_in, H_in, W_in,
        D_out, H_out, W_out, kernel_size, stride, padding
    );

    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, int groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty_like(input);
    int total_elements = N * C * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D, H, W, groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_cuda(torch::Tensor input, int kernel_size, 
                                      int stride, int padding, 
                                      int out_channels);
torch::Tensor group_norm_cuda(torch::Tensor input, int groups, float eps);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        x = custom_ops.conv_transpose_relu_cuda(
            x, self.conv_transpose.kernel_size[0], 
            self.conv_transpose.stride[0], 
            self.conv_transpose.padding[0], 
            self.conv_transpose.out_channels
        )
        x = custom_ops.group_norm_cuda(
            x, self.group_norm.num_groups, self.group_norm.eps
        )
        return x