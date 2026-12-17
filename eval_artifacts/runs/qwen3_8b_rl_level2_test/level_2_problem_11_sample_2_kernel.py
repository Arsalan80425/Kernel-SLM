import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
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
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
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
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int num_groups, int group_size,
    float eps,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int output_h, int output_w,
    int channels_per_group, int spatial_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * num_groups * output_h * output_w * group_size;
    if (idx >= total_elements) return;

    int n = idx / (num_groups * output_h * output_w * group_size);
    int g = (idx / (output_h * output_w * group_size)) % num_groups;
    int oy = (idx / (output_h * group_size)) % output_h;
    int ow = (idx / group_size) % output_w;
    int c = (idx % group_size) + g * channels_per_group;

    int start_h = oy * stride_h - padding;
    int start_w = ow * stride_w - padding;
    float max_val = -INFINITY;

    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int h = start_h + i;
            int w = start_w + j;
            if (h >= 0 && h < H && w >= 0 && w < W) {
                int input_idx = n * C * H * W + c * H * W + h * W + w;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float max_val_block = block_reduce_max(max_val);
    __shared__ float max_shared;
    if (threadIdx.x == 0) {
        max_shared = max_val_block;
    }
    __syncthreads();
    float max_val = max_shared;

    float sum = 0.0f;
    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int h = start_h + i;
            int w = start_w + j;
            if (h >= 0 && h < H && w >= 0 && w < W) {
                int input_idx = n * C * H * W + c * H * W + h * W + w;
                float val = input[input_idx] - max_val;
                sum += val * val;
            }
        }
    }

    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        sum = sum / kernel_size / kernel_size;
    }
    __syncthreads();

    float inv_std = rsqrtf(sum + eps);
    float normalized = (input[idx] - max_val) * inv_std;

    int output_idx = n * num_groups * output_h * output_w * group_size + g * output_h * output_w * group_size + oy * output_w * group_size + ow * group_size + threadIdx.x;
    output[output_idx] = normalized * gamma[c] + beta[c];
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size,
    int stride,
    int padding,
    int num_groups,
    int group_size,
    float eps
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_h = stride;
    int stride_w = stride;

    int output_h = (H + 2 * padding - kernel_h) / stride + 1;
    int output_w = (W + 2 * padding - kernel_w) / stride + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_elements = N * num_groups * output_h * output_w * group_size;
    int block_size = 32;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        num_groups, group_size,
        eps,
        kernel_h, kernel_w,
        stride_h, stride_w,
        output_h, output_w,
        C / num_groups, H * W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor gamma, torch::Tensor beta, int kernel_size, int stride, int padding, int num_groups, int group_size, float eps);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        num_groups = self.group_norm.num_groups
        group_size = self.group_norm.num_channels // num_groups

        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.group_norm.weight,
            self.group_norm.bias,
            kernel_size,
            stride,
            padding,
            num_groups,
            group_size,
            self.batch_norm.eps
        )