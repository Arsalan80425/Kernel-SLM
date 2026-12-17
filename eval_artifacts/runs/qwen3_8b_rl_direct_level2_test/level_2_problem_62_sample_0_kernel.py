import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused linear, group norm, leaky ReLU, and element-wise sum
source = """
#include <torch/extension.h>
#include <cmath>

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

__global__ void fused_gn_leaky_relu_sum_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    int N, int C, int H, int W,
    int num_groups, float eps, float negative_slope
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h = blockIdx.z;

    if (n >= N || c >= C || h >= H) return;

    int group_size = C / num_groups;
    int group_idx = c / group_size;
    int group_c_start = group_idx * group_size;
    int group_c_end = group_c_start + group_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        int c_in_group = group_c_start + i;
        if (c_in_group >= group_c_end) break;
        int idx = ((n * C + c_in_group) * H + h) * W;
        float val = input[idx];
        sum_sq += val * val;
    }

    sum_sq = block_reduce_sum(sum_sq);

    if (threadIdx.x == 0) {
        float mean = sum_sq / group_size;
        float inv_std = rsqrtf(mean + eps);
        float gamma_val = gamma[group_c_start];
        float beta_val = beta[group_c_start];
        mean = block_reduce_sum(mean);
        inv_std = block_reduce_sum(inv_std);
        gamma_val = block_reduce_sum(gamma_val);
        beta_val = block_reduce_sum(beta_val);
        mean = (mean / group_size);
        inv_std = rsqrtf(mean + eps);
        gamma_val = gamma_val / group_size;
        beta_val = beta_val / group_size;
        __shared__ float s_mean, s_inv_std, s_gamma, s_beta;
        s_mean = mean;
        s_inv_std = inv_std;
        s_gamma = gamma_val;
        s_beta = beta_val;
        __syncthreads();
    }

    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        int c_in_group = group_c_start + i;
        if (c_in_group >= group_c_end) break;
        int idx = ((n * C + c_in_group) * H + h) * W;
        float val = input[idx];
        val = (val - s_mean) * s_inv_std * s_gamma + s_beta;
        val = fmaxf(val * negative_slope, val);
        val += val;
        output[idx] = val;
    }
}

torch::Tensor fused_gn_leaky_relu_sum_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    float eps,
    float negative_slope
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);

    dim3 grid(N, C, H);
    dim3 block(256);

    fused_gn_leaky_relu_sum_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W,
        num_groups, eps, negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gn_leaky_relu_sum_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    float eps,
    float negative_slope
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gn_leaky_relu_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super().__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, x):
        x = self.fc(x)
        return fused_ops.fused_gn_leaky_relu_sum_cuda(
            x,
            self.gn.weight,
            self.gn.bias,
            self.gn.num_groups,
            self.gn.eps,
            self.leaky_relu.negative_slope
        )