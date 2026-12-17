import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3d, GroupNorm, and Mean
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv_group_norm_mean_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    const float* gamma,
    const float* beta,
    int N,
    int C,
    int D,
    int H,
    int W,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int num_groups,
    int group_size,
    int output_d,
    int output_h,
    int output_w
) {
    const int batch_idx = blockIdx.x;
    const int group_idx = threadIdx.x;

    if (batch_idx >= N || group_idx >= num_groups) {
        output[batch_idx * num_groups] = 0.0f;
        return;
    }

    const int group_start_channel = group_idx * group_size;
    const int group_end_channel = (group_idx + 1) * group_size;

    const float* group_input = input + batch_idx * C * D * H * W;
    float* output_ptr = output + batch_idx * num_groups;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    const int input_d_start = padding_d;
    const int input_h_start = padding_h;
    const int input_w_start = padding_w;

    const int output_d_end = output_d - 1;
    const int output_h_end = output_h - 1;
    const int output_w_end = output_w - 1;

    for (int od = input_d_start; od <= output_d_end; od += stride_d) {
        const int input_d = od * stride_d + dilation_d * (dilation_d - 1);
        if (input_d < padding_d || input_d >= D + padding_d) continue;

        for (int oh = input_h_start; oh <= output_h_end; oh += stride_h) {
            const int input_h = oh * stride_h + dilation_h * (dilation_h - 1);
            if (input_h < padding_h || input_h >= H + padding_h) continue;

            for (int ow = input_w_start; ow <= output_w_end; ow += stride_w) {
                const int input_w = ow * stride_w + dilation_w * (dilation_w - 1);
                if (input_w < padding_w || input_w >= W + padding_w) continue;

                for (int c = group_start_channel; c < group_end_channel; c++) {
                    const int input_idx = input_d * H * W * C + input_h * W * C + input_w * C + c;
                    const float val = group_input[input_idx];

                    sum += val;
                    sum_sq += val * val;
                }
            }
        }
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    const float mean = sum / (group_size * output_d * output_h * output_w);
    const float variance = (sum_sq / (group_size * output_d * output_h * output_w)) - (mean * mean);

    output_ptr[group_idx] = mean;
}

torch::Tensor fused_conv_group_norm_mean_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int output_d = (D + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    const int output_h = (H + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    const int output_w = (W + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;

    const int kernel_d = kernel_size;
    const int kernel_h = kernel_size;
    const int kernel_w = kernel_size;
    const int stride_d = stride;
    const int stride_h = stride;
    const int stride_w = stride;
    const int padding_d = padding;
    const int padding_h = padding;
    const int padding_w = padding;
    const int dilation_d = dilation;
    const int dilation_h = dilation;
    const int dilation_w = dilation;

    const int num_groups = C / 2;
    const int group_size = C / num_groups;

    auto output = torch::zeros({N, num_groups}, input.options());

    const int block_size = 256;
    const int grid_size = N;

    fused_conv_group_norm_mean_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        N,
        C,
        D,
        H,
        W,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        dilation_d,
        dilation_h,
        dilation_w,
        num_groups,
        group_size,
        output_d,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_group_norm_mean_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_group_norm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_conv_group_norm_mean_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.weight,
            self.group_norm.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0]
        )