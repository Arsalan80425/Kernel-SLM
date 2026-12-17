```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + GroupNorm + min + clamp + dropout
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv_groupnorm_min_clamp_dropout_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var,
    const float* min_val, const float* max_val,
    float* output, int N, int C, int D, int H, int W,
    int kernel_size, int stride, int padding, int groups,
    float eps, float dropout_p, int block_size
) {
    int idx = blockIdx.x * block_size + threadIdx.x;
    if (idx >= N * C * D * H * W) return;

    int n = idx / (C * D * H * W);
    int c = (idx / (D * H * W)) % C;
    int d = (idx / (H * W)) % D;
    int h = (idx / W) % H;
    int w = idx % W;

    int group = c / groups;
    int channels_per_group = C / groups;

    // GroupNorm parameters
    float gamma = weight[group * channels_per_group];
    float beta = bias[group * channels_per_group];
    float mean = running_mean[group * channels_per_group];
    float var = running_var[group * channels_per_group];

    // Conv3d parameters
    int input_d = d + 2 * padding;
    int input_h = h + 2 * padding;
    int input_w = w + 2 * padding;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute spatial window
    for (int kd = -padding; kd <= kernel_size - padding - 1; ++kd) {
        for (int kh = -padding; kh <= kernel_size - padding - 1; ++kh) {
            for (int kw = -padding; kw <= kernel_size - padding - 1; ++kw) {
                int input_d2 = input_d + kd;
                int input_h2 = input_h + kh;
                int input_w2 = input_w + kw;

                if (input_d2 >= 0 && input_d2 < D && input_h2 >= 0 && input_h2 < H && input_w2 >= 0 && input_w2 < W) {
                    for (int c_in = 0; c_in < channels_per_group; ++c_in) {
                        int input_idx = n * C * D * H * W + (c_in + group * channels_per_group) * D * H * W + input_d2 * H * W + input_h2 * W + input_w2;
                        float val = input[input_idx];
                        sum += val;
                        sum_sq += val * val;
                    }
                }
            }
        }
    }

    float mean_val = block_reduce_sum(sum) / (kernel_size * kernel_size * kernel_size);
    float var_val = (block_reduce_sum(sum_sq) / (kernel_size * kernel_size * kernel_size)) - (mean_val * mean_val);

    // GroupNorm calculation
    float normalized_val = (sum / kernel_size) * gamma + beta;
    normalized_val = (normalized_val - mean) / sqrtf(var + eps);

    // Min and clamp
    normalized_val = fminf(fmaxf(normalized_val, *min_val), *max_val);

    // Dropout
    float random_val = (float)rand() / RAND_MAX;
    if (random_val > dropout_p) {
        normalized_val = 0.0f;
    } else {
        normalized_val /= (1.0f - dropout_p);
    }

    int output_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
    output[output_idx] = normalized_val;
}

torch::Tensor fused_conv_groupnorm_min_clamp_dropout_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    float min_val, float max_val, float dropout_p, int kernel_size
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int block_size = 256;
    int num_blocks = (N * C * D * H * W + block_size - 1) / block_size;

    fused_conv_groupnorm_min_clamp_dropout_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        &min_val, &max_val,
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, 1, 0, 1,  // stride=1, padding=0
        1,  // groups=1
        1e-5,  // default eps
        dropout_p,
        block_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_groupnorm_min_clamp_dropout_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var,
    float min_val, float max_val, float dropout_p, int kernel_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_groupnorm_min_clamp_dropout_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        return fused_ops.fused_conv_groupnorm_min_clamp_dropout_cuda(
            x, self.norm.weight, self.norm.bias,
            self.norm.running_mean, self.norm.running_var,
            self.norm.min_val, self.norm.max_val, self.dropout.p