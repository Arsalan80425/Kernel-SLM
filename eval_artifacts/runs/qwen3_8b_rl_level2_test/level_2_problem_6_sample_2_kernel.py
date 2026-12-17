import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for each operation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

// Convolution kernel
__global__ void conv3d_kernel(const float *input, const float *weight, float *output,
                              int N, int C_in, int D_in, int H_in, int W_in,
                              int C_out, int D_out, int H_out, int W_out,
                              int kernel_D, int kernel_H, int kernel_W,
                              int stride_D, int stride_H, int stride_W) {
    int n = blockIdx.x;
    int c_out = blockIdx.y;
    int d_out = blockIdx.z;
    int h_out = threadIdx.x;
    int w_out = threadIdx.y;

    if (n >= N || c_out >= C_out || d_out >= D_out || h_out >= H_out || w_out >= W_out) return;

    int d_in_start = d_out * stride_D;
    int h_in_start = h_out * stride_H;
    int w_in_start = w_out * stride_W;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_out_start + kw;
                if (d_in < D_in && h_in < H_in && w_in < W_in) {
                    sum += input[n*C_in*D_in*H_in*W_in + c_out*C_out*D_out*H_out*W_out + d_in*H_in*W_in + h_in*W_in + w_in];
                }
            }
        }
    }
    output[n*C_out*D_out*H_out*W_out + c_out*D_out*H_out*W_out + d_out*H_out*W_out + h_out*W_out + w_out] = sum;
}

// Softmax kernel
__global__ void softmax_kernel(const float *input, float *output, int N, int C, int D, int H, int W) {
    int n = blockIdx.x;
    int c = threadIdx.x;
    if (n >= N || c >= C) return;

    float max_val = -INFINITY;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                max_val = fmaxf(max_val, input[n*C*D*H*W + c*D*H*W + d*H*W + h*W + w]);
            }
        }
    }

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                float val = input[n*C*D*H*W + c*D*H*W + d*H*W + h*W + w] - max_val;
                output[n*C*D*H*W + c*D*H*W + d*H*W + h*W + w] = expf(val);
                sum += expf(val);
            }
        }
    }

    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                output[n*C*D*H*W + c*D*H*W + d*H*W + h*W + w] /= sum;
            }
        }
    }
}

// Max pooling kernel
__global__ void max_pool3d_kernel(const float *input, float *output,
                                  int N, int C, int D_in, int H_in, int W_in,
                                  int D_out, int H_out, int W_out,
                                  int kernel_D, int kernel_H, int kernel_W,
                                  int stride_D, int stride_H, int stride_W) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int d_out = blockIdx.z;
    int h_out = threadIdx.x;
    int w_out = threadIdx.y;

    if (n >= N || c >= C || d_out >= D_out || h_out >= H_out || w_out >= W_out) return;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_D; ++kd) {
        for (int kh = 0; kh < kernel_H; ++kh) {
            for (int kw = 0; kw < kernel_W; ++kw) {
                int d_in = d_out * stride_D + kd;
                int h_in = h_out * stride_H + kh;
                int w_in = w_out * stride_W + kw;
                if (d_in < D_in && h_in < H_in && w_in < W_in) {
                    max_val = fmaxf(max_val, input[n*C*D_in*H_in*W_in + c*D_in*H_in*W_in + d_in*H_in*W_in + h_in*W_in + w_in]);
                }
            }
        }
    }
    output[n*C*D_out*H_out*W_out + c*D_out*H_out*W_out + d_out*H_out*W_out + h_out*W_out + w_out] = max_val;
}

// C++ wrapper functions
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight,
                          int kernel_size, int stride) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in - kernel_size) / stride + 1;
    int H_out = (H_in - kernel_size) / stride + 1;
    int W_out = (W_in - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    dim3 grid(N, C_out, D_out);
    dim3 block(H_out, W_out);

    conv3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride
    );

    return output;
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty_like(input);

    dim3 grid(N, C);
    dim3 block(D, H, W);

    softmax_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in - kernel_size) / stride + 1;
    int H_out = (H_in - kernel_size) / stride + 1;
    int W_out = (W_in - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    dim3 grid(N, C, D_out);
    dim3 block(H_out, W_out);

    max_pool3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride);
torch::Tensor softmax_cuda(torch::Tensor input);
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda', 'softmax_cuda', 'max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward(self, x):
        x = custom_ops.conv3d_cuda(x, self.conv.weight, self.conv.kernel_size[0], self.conv.stride[0])
        x = custom_ops.softmax_cuda(x)
        x = custom_ops.max_pool3d_cuda(x, self.pool1.kernel_size[0], self.pool1.stride[0])
        x = custom_ops.max_pool3d_cuda(x, self.pool2.kernel_size[0], self.pool2.stride[0])
        return x