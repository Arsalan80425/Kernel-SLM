import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, GroupNorm, and mean reduction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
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

__global__ void fused_kernel(
    const float* input, float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    float eps, int num_groups
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    int C_out_per_group = C_out / num_groups;
    int C_in_per_group = C / num_groups;

    float sum_sq = 0.0f;
    for (int d_out = threadIdx.x; d_out < D_out; d_out += blockDim.x) {
        for (int h_out = threadIdx.y; h_out < H_out; h_out += blockDim.y) {
            for (int w_out = threadIdx.z; w_out < W_out; w_out += blockDim.z) {
                for (int g = threadIdx.s0; g < num_groups; g += blockDim.s0) {
                    int start_d_in = d_out * 2;
                    int start_h_in = h_out * 2;
                    int start_w_in = w_out * 2;

                    for (int dd = 0; dd < 2; ++dd) {
                        int d_in = start_d_in + dd;
                        if (d_in >= D_in) continue;

                        for (int dh = 0; dh < 2; ++dh) {
                            int h_in = start_h_in + dh;
                            if (h_in >= H_in) continue;

                            for (int dw = 0; dw < 2; ++dw) {
                                int w_in = start_w_in + dw;
                                if (w_in >= W_in) continue;

                                for (int c = 0; c < C_in_per_group; ++c) {
                                    int c_out = g * C_out_per_group + c;
                                    int input_idx = batch_idx * C * D_in * H_in * W_in +
                                                    c_out * D_in * H_in * W_in +
                                                    d_in * H_in * W_in +
                                                    h_in * W_in +
                                                    w_in;
                                    sum_sq += input[input_idx] * input[input_idx];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    sum_sq = block_reduce_sum(sum_sq);
    if (threadIdx.x == 0) {
        float mean = sum_sq / (C_out * D_out * H_out * W_out);
        output[batch_idx] = sqrtf(mean + eps);
    }
}

torch::Tensor fused_op_cuda(
    torch::Tensor input, int C_out, int D_out, int H_out, int W_out,
    float eps, int num_groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    auto output = torch::empty({N, 1}, input.options());

    int block_size = 16;
    dim3 grid(N);
    dim3 block(block_size, block_size, block_size, 1);

    fused_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        eps, num_groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, int C_out, int D_out, int H_out, int W_out,
                           float eps, int num_groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.conv.out_channels,
            self.conv.output_size[0],
            self.conv.output_size[1],
            self.conv.output_size[2],
            self.group_norm.eps,
            self.group_norm.num_groups
        )