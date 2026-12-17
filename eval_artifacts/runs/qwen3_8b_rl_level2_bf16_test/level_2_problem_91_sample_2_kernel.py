import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused activation and softmax
source = """
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_activation_kernel(const float* input, const float* bias, float scaling_factor, float* output, int num_elements, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int batch = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int h = remainder / (C * W);
    remainder %= (C * W);
    int w = remainder / C;
    int c = remainder % C;

    float val = input[idx];
    val = val - block_reduce_max(val);

    float sum = block_reduce_sum(val);
    val = expf(val) / sum;

    val += bias[c];
    val *= scaling_factor;
    val = 1.0f / (1.0f + expf(-val));
    output[idx] = val;
}

torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_activation_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        num_elements,
        C
    );

    return output;
}

torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch, channels, height, width)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (out_channels, in_channels, kernel_h, kernel_w)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (out_channels,)");
    
    int batch = input.size(0);
    int in_channels = input.size(1);
    int in_h = input.size(2);
    int in_w = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int out_channels = weight.size(0);

    int out_h = (in_h + 2 * padding_h - kernel_h) / stride_h + output_padding_h;
    int out_w = (in_w + 2 * padding_w - kernel_w) / stride_w + output_padding_w;

    auto output = torch::empty({batch, out_channels, out_h, out_w}, input.options());

    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    const float* input_ptr = input.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = batch * out_channels * out_h * out_w;

    conv_transpose_kernel<<<grid_size, block_size>>>(
        input_ptr, weight_ptr, bias_ptr, output_ptr,
        batch, in_channels, out_channels, kernel_h, kernel_w,
        in_h, in_w, out_h, out_w,
        stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor bias, float scaling_factor);
torch::Tensor conv_transpose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = fused_ops.conv_transpose_cuda(x, self.conv_transpose.weight, self.bias, self.conv_transpose.stride[0], self.conv_transpose.stride[1],
                                         self.conv_transpose.padding[0], self.conv_transpose.padding[1],
                                         self.conv_transpose.output_padding[0], self.conv_transpose.output_padding[1])
        x = fused_ops.fused_activation_cuda(x, self.bias, self.scaling_factor)
        return x