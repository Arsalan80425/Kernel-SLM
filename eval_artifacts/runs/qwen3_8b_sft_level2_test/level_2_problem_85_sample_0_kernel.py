import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for convolution, group norm, scaling, max pooling, and clamping
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(v);
}

__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, max_val, num_elements);
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, float eps) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int channels_per_group = C / num_groups;

    auto x_flat = x.contiguous().view(B * num_groups, channels_per_group, H * W);
    auto output = torch::empty_like(x_flat);

    const int block_size = 256;
    const int grid_size = B * num_groups * H * W / block_size + 1;

    group_norm_kernel<<<grid_size, block_size>>>(
        x_flat.data_ptr<float>(),
        output.data_ptr<float>(),
        eps,
        B,
        num_groups,
        channels_per_group,
        H * W
    );

    return output.view(x.sizes());
}

torch::Tensor maxpool2d_cuda(torch::Tensor x, int kernel_size) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int out_H = (H + 1) / kernel_size;
    int out_W = (W + 1) / kernel_size;

    auto output = torch::empty({B, C, out_H, out_W}, x.options());

    const int block_size = 256;
    const int grid_size = B * C * out_H * out_W / block_size + 1;

    maxpool_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_size,
        H, W, out_H, out_W
    );

    return output;
}

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride, int padding) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);
    int kW = weight.size(2);
    int kH = weight.size(3);
    int C_out = weight.size(0);

    int H_out = (H + 2 * padding - kH) / stride + 1;
    int W_out = (W + 2 * padding - kW) / stride + 1;

    auto output = torch::empty({B, C_out, H_out, W_out}, x.options());

    const int block_size = 256;
    const int grid_size = B * C_out * H_out * W_out / block_size + 1;

    conv_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        C_out, kW, kH,
        H_out, W_out,
        stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, float eps);
torch::Tensor maxpool2d_cuda(torch::Tensor x, int kernel_size);
torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'clamp_cuda',
        'group_norm_cuda',
        'maxpool2d_cuda',
        'conv2d_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(*scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = custom_ops.conv2d_cuda(x, self.conv.weight, self.conv.bias, self.conv.stride[0], self.conv.padding[0])
        x = custom_ops.group_norm_cuda(x, self.group_norm.num_groups, self.group_norm.eps)
        x = x * self.scale
        x = custom_ops.maxpool2d_cuda(x, self.maxpool.kernel_size)
        x = custom_ops.clamp_cuda(x, self.clamp_min, self.clamp_max)
        return x