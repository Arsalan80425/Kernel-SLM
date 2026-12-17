```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for each operation
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv2d_kernel(const float* input, float* output, int in_channels, int out_channels, 
                              int H_in, int W_in, int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int B = idx / (out_channels * H_out * W_out);
    int C_out = (idx / (H_out * W_out)) % out_channels;
    int H_out = (H_in - kernel_size + 2*padding)/stride + 1;
    int W_out = (W_in - kernel_size + 2*padding)/stride + 1;
    int H = (idx / W_out) % H_out;
    int W = idx % W_out;

    float sum = 0.0f;
    for (int i=0; i<kernel_size; ++i) {
        for (int j=0; j<kernel_size; ++j) {
            int input_H = H + i - kernel_size/2;
            int input_W = W + j - kernel_size/2;
            if (input_H >=0 && input_H < H_in && input_W >=0 && input_W < W_in) {
                int input_idx = B * in_channels * H_in * W_in + C_out * H_in * W_in + input_H * W_in + input_W;
                sum += input[input_idx];
            }
        }
    }
    output[idx] = sum / (kernel_size * kernel_size);
}

__global__ void group_norm_kernel(const float* input, float* output, int N, int C, int H, int W,
                                  int groups, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int c = (idx / (H * W)) % C;
    int g = (idx / (C * H * W)) % groups;
    int s = (idx / (groups * H * W)) % C;
    int h = (idx / (s * W)) % H;
    int w = idx % W;

    int start_c = g * C / groups;
    int end_c = (g+1)*C / groups;

    float sum = 0.0f;
    for (int i=start_c; i<end_c; ++i) {
        int input_idx = N * C * H * W + idx + (i - start_c)*H*W;
        sum += input[input_idx];
    }
    float mean = sum / (end_c - start_c);

    sum = 0.0f;
    for (int i=start_c; i<end_c; ++i) {
        int input_idx = N * C * H * W + idx + (i - start_c)*H*W;
        sum += (input[input_idx] - mean) * (input[input_idx] - mean);
    }
    float inv_std = rsqrtf(sum / (end_c - start_c) + eps);

    for (int i=start_c; i<end_c; ++i) {
        int input_idx = N * C * H * W + idx + (i - start_c)*H*W;
        output[input_idx] = (input[input_idx] - mean) * inv_std;
    }
}

__global__ void tanh_hardswish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = input[idx];
    float t = tanhf(x);
    float s = (x + 3.0f) / 6.0f;
    output[idx] = t * fmaxf(0.0f, fminf(s, 1.0f));
}

__global__ void logsumexp_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int c = (idx / (H * W)) % C;
    int n = idx / (C * H * W);

    float max_val = -INFINITY;
    for (int i=0; i<3; ++i) {
        int input_idx = n * C * H * W + c * H * W + idx % (H * W) + i * H * W;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int i=0; i<3; ++i) {
        int input_idx = n * C * H * W + c * H * W + idx % (H * W) + i * H * W;
        sum += expf(input[input_idx] - max_val);
    }
    sum = logf(sum) + max_val;

    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, int in_channels, int out_channels, 
                          int kernel_size, int stride, int padding) {
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in - kernel_size + 2*padding)/stride + 1;
    int W_out = (W_in - kernel_size + 2*padding)/stride + 1;
    auto output = torch::empty({input.size(0), out_channels, H_out, W_out}, input.options());

    int num_blocks = (out_channels * H_out * W_out + 255) / 256;
    conv2d_kernel<<<num_blocks, 256>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels, out_channels,
        H_in, W_in, kernel_size, stride, padding
    );
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, int groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);

    int num_blocks = (N * C * H * W + 255) / 256;
    group_norm_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        groups, eps
    );
    return output;
}

torch::Tensor tanh_hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_blocks = (input.numel() + 255) / 256;
    tanh_hardswish_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input.numel()
    );
    return output;
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty({N, C, H, W}, input.options());

    int num_blocks = (N * C * H * W + 255) / 256;
    logsumexp_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, int in_channels, int out_channels, 
                          int kernel_size, int stride, int padding);
torch::Tensor group_norm_cuda(torch::Tensor input, int groups, float eps);
torch::Tensor tanh_hardswish_cuda(torch::Tensor input);
torch::Tensor logsumexp_cuda(torch::Tensor input);
"""

# Compile and load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'conv2d_cuda', 'group_norm_cuda', 'tanh_hardswish_cuda', 'logsumexp_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps)
        self.tanh = nn.Tanh()
        self.hard_swish = nn.Hardswish()

    def forward(self, x):
        # Conv2d with default stride and padding
        x = custom_ops.conv2d_cuda(x, self.conv.in_channels, self.conv.out_channels,
                                 self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0])
        # GroupNorm
        x = custom_ops.group_norm_cuda(x, self.group_norm.num_groups, self.group_norm.eps