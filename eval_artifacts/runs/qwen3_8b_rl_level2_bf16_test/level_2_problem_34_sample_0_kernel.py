import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void layer_norm_gelu_scale_kernel(const float* input, float* output, const float* weight, const float* bias, float eps, float scaling_factor, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int c = (idx / (D * H * W)) % C;
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < N * D * H * W; ++i) {
        int n = (idx + i) / (C * D * H * W);
        int c_ = (idx + i) % C;
        if (c_ == c) {
            int d = (idx + i) / (C * H * W);
            d = d % D;
            int h = (idx + i) / (C * D * W);
            h = h % H;
            int w = (idx + i) % W;
            sum += input[n * C * D * H * W + c_ * D * H * W + d * H * W + h * W + w];
            sum_sq += input[n * C * D * H * W + c_ * D * H * W + d * H * W + h * W + w] * input[n * C * D * H * W + c_ * D * H * W + d * H * W + h * W + w];
        }
    }

    float mean = block_reduce_sum(sum) / (N * D * H * W);
    float var = block_reduce_sum(sum_sq) / (N * D * H * W) - mean * mean;
    float inv_std = rsqrtf(var + eps);

    float x = input[idx];
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[idx] = (gelu * inv_std * weight[c] + bias[c]) * scaling_factor;
}

torch::Tensor layer_norm_gelu_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps, float scaling_factor) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int num_elements = N * C * D * H * W;

    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    layer_norm_gelu_scale_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        eps,
        scaling_factor,
        N,
        C,
        D,
        H,
        W
    );

    return output;
}

torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int output_d = (input_d + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({batch_size, in_channels, output_d, output_h, output_w}, input.options());

    const int block_size = 256;
    const int grid_size = output.numel() / block_size + 1;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_d, input_h, input_w,
        output_d, output_h, output_w,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w);
torch::Tensor layer_norm_gelu_scale_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float eps, float scaling_factor);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda', 'layer_norm_gelu_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        x = custom_ops.conv_transpose3d_cuda(x, self.conv_transpose.weight, self.conv_transpose.bias, stride[0], stride[1], stride[2], padding[0], padding[1], padding[2])
        x = custom_ops.layer_norm_gelu_scale_cuda(x, self.layer_norm.weight, self.layer_norm.bias, self.layer_norm.eps, self.scaling_factor)
        return x