import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d with fused softmax and sum reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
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
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void softmax_kernel(float *input, int num_elements, int dim_size) {
    extern __shared__ float shm[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int lane_id = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    float val = input[idx];
    val = warp_reduce_max(val);
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();

    val = (lane_id == 0) ? shm[warp_id] : -INFINITY;
    val = warp_reduce_max(val);
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();

    val = (lane_id == 0) ? shm[warp_id] : -INFINITY;
    val = warp_reduce_sum(val);
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();

    val = (lane_id == 0) ? shm[warp_id] : 0.0f;
    val = warp_reduce_sum(val);
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();

    float max_val = (lane_id == 0) ? shm[warp_id] : -INFINITY;
    float sum_val = (lane_id == 0) ? shm[warp_id] : 0.0f;

    val = expf(input[idx] - max_val);
    val = warp_reduce_sum(val);
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();

    val = (lane_id == 0) ? shm[warp_id] : 0.0f;
    val = warp_reduce_sum(val);
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();

    if (lane_id == 0) {
        input[idx] = val / sum_val;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input, int dim) {
    int num_elements = input.numel();
    int dim_size = input.size(dim);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    softmax_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        input.data_ptr<float>(), num_elements, dim_size
    );
    return input;
}

torch::Tensor conv_transpose_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w) {
    int batch_size = x.size(0);
    int in_channels = x.size(1);
    int input_h = x.size(2);
    int input_w = x.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int out_channels = weight.size(0);
    int stride_h_ = stride_h;
    int stride_w_ = stride_w;
    int padding_h_ = padding_h;
    int padding_w_ = padding_w;

    int output_h = (input_h + 2 * padding_h_ - kernel_h) / stride_h_ + output_padding_h + 1;
    int output_w = (input_w + 2 * padding_w_ - kernel_w) / stride_w_ + output_padding_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, x.options());

    int num_output_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    const float *weight_ptr = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    conv_transpose_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight_ptr,
        bias_ptr,
        output_ptr,
        batch_size,
        in_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h_,
        stride_w_,
        padding_h_,
        padding_w_,
        output_padding_h,
        output_padding_w,
        output_h,
        output_w,
        out_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input, int dim);
torch::Tensor conv_transpose_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda', 'conv_transpose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight
        bias = self.conv2d.bias
        stride_h, stride_w = self.conv2d.stride
        padding_h, padding_w = self.conv2d.padding
        output_padding_h, output_padding_w = self.conv2d.output_padding
        return custom_ops.conv_transpose_cuda(x, weight, bias, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w)