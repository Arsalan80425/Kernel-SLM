import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv3d + GroupNorm + Mean reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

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

    val = (threadIdx.x < (blockDim.x / WARP_SIZE)) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);

    return val;
}

__global__ void fused_conv_group_norm_mean_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int groups, int C_per_group, float eps, bool affine,
    const float* gamma, const float* beta
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int input_offset = n * C * D * H * W;
    int output_offset = n;

    int total_elements = D * H * W * kernel_d * kernel_h * kernel_w;
    float sum = 0.0f;

    for (int d = 0; d < kernel_d; ++d) {
        int start_d = padding_d + d;
        for (int h = 0; h < kernel_h; ++h) {
            int start_h = padding_h + h;
            for (int w = 0; w < kernel_w; ++w) {
                int start_w = padding_w + w;
                int output_d = start_d;
                int output_h = start_h;
                int output_w = start_w;
                int input_d = output_d;
                int input_h = output_h;
                int input_w = output_w;
                int input_c = C_per_group * blockIdx.y + threadIdx.y;
                int input_idx = input_offset + input_c * D * H * W + input_d * H * W + input_h * W + input_w;
                sum += __ldg(input + input_idx);
            }
        }
    }

    sum = block_reduce_sum(sum);

    float mean = sum / total_elements;
    float variance = 0.0f;

    for (int d = 0; d < kernel_d; ++d) {
        int start_d = padding_d + d;
        for (int h = 0; h < kernel_h; ++h) {
            int start_h = padding_h + h;
            for (int w = 0; w < kernel_w; ++w) {
                int start_w = padding_w + w;
                int output_d = start_d;
                int output_h = start_h;
                int output_w = start_w;
                int input_c = C_per_group * blockIdx.y + threadIdx.y;
                int input_idx = input_offset + input_c * D * H * W + output_d * H * W + output_h * W + output_w;
                float val = __ldg(input + input_idx) - mean;
                variance += val * val;
            }
        }
    }

    variance = block_reduce_sum(variance) / total_elements;
    float inv_std = rsqrtf(variance + eps);

    float norm_val = inv_std;

    if (affine) {
        int gamma_offset = blockIdx.y * C_per_group;
        float g = __ldg(gamma + gamma_offset);
        float b = __ldg(beta + gamma_offset);
        norm_val = g * norm_val + b;
    }

    __shared__ float s_val;
    if (threadIdx.y == 0) {
        s_val = norm_val;
    }
    __syncthreads();

    output[output_offset] = s_val;
}

torch::Tensor fused_conv_group_norm_mean_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding,
    int groups, int C_per_group, float eps, bool affine,
    torch::Tensor gamma, torch::Tensor beta
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    auto output = torch::empty({N}, input.options());

    dim3 grid(N, groups);
    dim3 block(C_per_group, 1, 1);

    fused_conv_group_norm_mean_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        groups, C_per_group, eps, affine,
        affine ? gamma.const_data_ptr<float>() : nullptr,
        affine ? beta.const_data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_group_norm_mean_cuda(
    torch::Tensor input, int kernel_size, int stride, int padding,
    int groups, int C_per_group, float eps, bool affine,
    torch::Tensor gamma, torch::Tensor beta
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_group_norm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_conv_group_norm_mean_cuda(
            x,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.group_norm.num_groups,
            self.group_norm.num_channels // self.group_norm.num_groups,
            self.group_norm.eps,
            self.group_norm.affine,
            self.group_norm.weight if self.group_norm.affine else torch.empty(0),
            self.group_norm.bias if self.group_norm.affine else torch.empty(0)
        )