import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3D + HardSwish + GroupNorm + Mean Pooling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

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
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_kernel(
    const float *input,
    float *output,
    int B, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    float *gamma, float *beta,
    int G, int C_per_group,
    float eps,
    int N, int C_total, int D_out_total, int H_out_total, int W_out_total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_total) return;

    int b = idx / C_total;
    int c = idx % C_total;

    int c_in_group = c % C_per_group;
    int group_idx = c / C_per_group;

    float sum = 0.0f;

    for (int d_out = 0; d_out < D_out; ++d_out) {
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                int d_in = d_out * 2 + 1;
                int h_in = h_out * 2 + 1;
                int w_in = w_out * 2 + 1;

                int input_idx = ((b * C + c) * D_in + d_in) * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];

                // HardSwish
                val = fmaxf(0.0f, fminf(val + 3.0f, 6.0f)) * val / 6.0f;

                // GroupNorm
                float mean = val;
                float var = val * val;
                sum += val;
            }
        }
    }

    float mean = block_reduce_sum(sum) / (D_out * H_out * W_out);
    float inv_std = rsqrtf(block_reduce_sum(var) / (D_out * H_out * W_out) + eps);

    // Apply affine transformation
    float normalized = (val - mean) * inv_std;
    float output_val = normalized * gamma[group_idx] + beta[group_idx];
    output[idx] = output_val;
}

torch::Tensor fused_cuda(
    torch::Tensor input,
    int64_t out_channels,
    std::vector<int64_t> kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t groups,
    std::vector<int64_t> output_size,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C, D_in, H_in, W_in)");
    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t D_in = input.size(2);
    int64_t H_in = input.size(3);
    int64_t W_in = input.size(4);

    int64_t D_out = output_size[0];
    int64_t H_out = output_size[1];
    int64_t W_out = output_size[2];

    auto output = torch::empty({N, out_channels}, input.options());

    int64_t block_size = 256;
    int64_t num_blocks = (N * out_channels + block_size - 1) / block_size;

    fused_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        groups,
        C / groups,
        eps,
        N, out_channels, D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(
    torch::Tensor input,
    int64_t out_channels,
    std::vector<int64_t> kernel_size,
    int64_t stride,
    int64_t padding,
    int64_t groups,
    std::vector<int64_t> output_size,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps
);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_cuda(
            x,
            self.conv.out_channels,
            self.conv.kernel_size,
            self.conv.stride,
            self.conv.padding,
            self.group_norm.num_groups,
            self.group_norm.num_channels,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.eps
        )