import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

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
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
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

__global__ void logsumexp_kernel(const float* input, float* output, int channels) {
    const int b = blockIdx.x / (D * H * W);
    const int remainder = blockIdx.x % (D * H * W);
    const int d = remainder / (H * W);
    const int hw = remainder % (H * W);
    const int h = hw / W;
    const int w = hw % W;
    
    float max_val = -INFINITY;
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        const int idx = b * channels * D * H * W + c * D * H * W + d * H * W + h * W + w;
        max_val = fmaxf(max_val, input[idx]);
    }
    
    max_val = block_reduce_max(max_val);
    
    float sum = 0.0f;
    for (int c = threadIdx.x; c < channels; c += blockDim.x) {
        const int idx = b * channels * D * H * W + c * D * H * W + d * H * W + h * W + w;
        sum += expf(input[idx] - max_val);
    }
    
    sum = block_reduce_sum(sum);
    output[blockIdx.x] = logf(sum) + max_val;
}

__global__ void fused_ops_kernel(const float* input, const float* bias, float* output, int channels, int D, int H, int W, int B) {
    const int b = blockIdx.x / (D * H * W);
    const int remainder = blockIdx.x % (D * H * W);
    const int d = remainder / (H * W);
    const int hw = remainder % (H * W);
    const int h = hw / W;
    const int w = hw % W;
    
    const int idx = b * channels * D * H * W + d * H * W + h * W + w;
    
    float val = input[idx];
    val = val * (1.0f / 6.0f) * (1.0f + tanhf(val + 3.0f));
    val -= bias[0];
    val = fminf(fmaxf(val, -1.0f), 1.0f);
    output[idx] = val;
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    const int B = input.size(0);
    const int channels = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    
    torch::Tensor output = torch::empty({B, 1, D, H, W}, input.options());
    const int total_blocks = B * D * H * W;
    const int block_size = 256;
    
    logsumexp_kernel<<<total_blocks, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        channels
    );
    
    return output;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias) {
    const int B = input.size(0);
    const int channels = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    const int total_blocks = B * D * H * W;
    
    fused_ops_kernel<<<total_blocks, 256>>>(
        input.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        input.data_ptr<float>(),
        channels,
        D,
        H,
        W,
        B
    );
    
    return input;
}
"""

cpp_src = """
torch::Tensor logsumexp_cuda(torch::Tensor input);
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias);
"""

custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['logsumexp_cuda', 'fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1))

    def forward(self, x):
        x = custom_ops.fused_ops_cuda(self.conv_transpose(x), self.bias)
        return x