import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for ConvTranspose3d, BatchNorm3d, and AvgPool3d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void batchnorm3d_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    const float* running_mean, const float* running_var,
    float eps, int C, int D, int H, int W, int N
) {
    int c = blockIdx.x;
    int n = blockIdx.y;
    int d = blockIdx.z;

    if (c >= C || n >= N || d >= D) return;

    int input_idx = n * C * D * H * W + c * D * H * W + d * H * W;
    int output_idx = n * C * D * H * W + c * D * H * W + d * H * W;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        for (int j = threadIdx.y; j < W; j += blockDim.y) {
            sum += input[input_idx + i * W + j];
        }
    }

    float mean = warp_reduce_sum(sum) / (H * W);
    float inv_std = rsqrtf(warp_reduce_sum((input[input_idx + i * W + j] - mean)*(input[input_idx + i * W + j] - mean)) / (H * W) + eps);

    float val = (input[input_idx + i * W + j] - mean) * inv_std;
    val = val * gamma[c] + beta[c];
    output[output_idx + i * W + j] = val;
}

torch::Tensor batchnorm3d_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                               torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty_like(input);
    int block_size = 16;
    dim3 grid(C, N, D);
    dim3 block(block_size, block_size);

    batchnorm3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        C, D, H, W, N
    );

    return output;
}

__global__ void avg_pool3d_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * D * H * W) return;

    int n = index / (C * D * H * W);
    int remainder = index % (C * D * H * W);
    int c = remainder / (D * H * W);
    remainder %= (D * H * W);
    int d = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int output_d = d / stride_d;
    int output_h = h / stride_h;
    int output_w = w / stride_w;

    int output_idx = n * C * D * H * W + c * D * H * W + output_d * H * W + output_h * W + output_w;
    float sum = 0.0f;

    for (int i = 0; i < kernel_d; ++i) {
        for (int j = 0; j < kernel_h; ++j) {
            for (int k = 0; k < kernel_w; ++k) {
                int input_d = output_d * stride_d + i;
                int input_h = output_h * stride_h + j;
                int input_w = output_w * stride_w + k;

                if (input_d >= D || input_h >= H || input_w >= W) break;
                sum += input[n * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w];
            }
        }
    }

    output[output_idx] = sum / (kernel_d * kernel_h * kernel_w);
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int output_d = (D + stride - kernel_size) / stride;
    int output_h = (H + stride - kernel_size) / stride;
    int output_w = (W + stride - kernel_size) / stride;

    auto output = torch::empty({N, C, output_d, output_h, output_w}, input.options());
    int num_blocks = output.numel();
    int block_size = 256;

    avg_pool3d_kernel<<<num_blocks/block_size + 1, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride
    );

    return output;
}
"""

cpp_src = """
torch::Tensor batchnorm3d_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                               torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['batchnorm3d_cuda', 'avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.avg_pool1 = nn.AvgPool3d(kernel_size=2)
        self.avg_pool2 = nn.AvgPool3d(kernel_size=2)

    def forward(self, x):
        x = custom_ops.avg_pool3d_cuda(x, 2, 2)
        x = custom_ops.avg_pool3d_cuda(x, 2, 2)
        return x