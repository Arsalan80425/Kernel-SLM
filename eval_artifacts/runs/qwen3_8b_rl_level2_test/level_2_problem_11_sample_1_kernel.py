```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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

__global__ void batchnorm_tanh_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, int N, int C, int H, int W) {
    const int c = blockIdx.x;
    const int num_elements = N * H * W;
    const float* gamma_val = gamma + c;
    const float* beta_val = beta + c;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        sum += input[i];
    }
    float mean = block_reduce_sum(sum) / num_elements;

    sum = 0.0f;
    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        sum += (input[i] - mean) * (input[i] - mean);
    }
    float inv_std = rsqrtf(block_reduce_sum(sum) / num_elements + eps);

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        float val = input[i] - mean;
        val = val * inv_std * gamma_val[i % W] + beta_val[i % W];
        output[i] = tanhf(val);
    }
}

__global__ __device__ void maxpool_kernel(const float* input, float* output, int N, int C, int H, int W) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int h_out = blockIdx.z;
    const int w_out = threadIdx.x;

    const int h_in_start = h_out * 2;
    const int w_in_start = w_out * 2;

    float max_val = -INFINITY;
    for (int i = h_in_start; i < h_in_start + 2; ++i) {
        for (int j = w_in_start; j < w_in_start + 2; ++j) {
            const int idx = n * C * H * W + c * H * W + i * W + j;
            if (idx < N * C * H * W) {
                max_val = fmaxf(max_val, input[idx]);
            }
        }
    }
    output[n * C * H_out * W_out + c * H_out * W_out + h_out * W_out + w_out] = max_val;
}

__global__ void groupnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, int N, int C, int H, int W, int num_groups) {
    const int n = blockIdx.x;
    const int g = blockIdx.y;
    const int c = blockIdx.z;
    const int group_size = C / num_groups;

    const int group_start = g * group_size;
    const int input_idx = n * C * H * W + group_start * H * W + c * H * W;
    const float* gamma_val = gamma + group_start * group_size + c;
    const float* beta_val = beta + group_start * group_size + c;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        sum += input[input_idx + i * W];
    }
    float mean = block_reduce_sum(sum) / H;

    sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        sum += (input[input_idx + i * W] - mean) * (input[input_idx + i * W] - mean);
    }
    float inv_std = rsqrtf(block_reduce_sum(sum) / H + eps);

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float val = input[input_idx + i * W] - mean;
        val = val * inv_std * gamma_val[i] + beta_val[i];
        output[n * C * H * W + group_start * H * W + c * H * W + i * W] = val;
    }
}

torch::Tensor batchnorm_tanh_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    for (int c = 0; c < C; ++c) {
        batchnorm_tanh_kernel<<<1, block_size>>>(
            input.const_data_ptr<float>(),
            output.mutable_data_ptr<float>(),
            gamma.const_data_ptr<float>(),
            beta.const_data_ptr<float>(),
            eps,
            N, C, H, W
        );
    }
    return output;
}

torch::Tensor maxpool_cuda(torch::Tensor input) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int H_out = H / 2;
    const int W_out = W / 2;
    torch::Tensor output = torch::empty({N, C, H_out, W_out}, input.options());
    const dim3 grid(N, C, H_out);
    const dim3 block(W_out);
    maxpool_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W
    );
    return output;
}

torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int num_groups = gamma.size(0);
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < num_groups; ++g) {
            for (int c = 0; c < C / num_groups; ++c) {
                groupnorm_kernel<<<1, block_size>>>(
                    input.const_data_ptr<float>(),
                    output.mutable_data_ptr<float>(),
                    gamma.const_data_ptr<float>(),
                    beta.const_data_ptr<float>(),
                    eps,
                    n, g, c,
                    N, C, H, W, num_groups
                );
            }
        }
    }
    return output;
}
"""

cpp_src = """
torch::Tensor batchnorm_tanh_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
torch::Tensor maxpool_cuda(torch::Tensor input);
torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['batchnorm_tanh_cuda', 'maxpool_cuda', 'groupnorm_cuda'],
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
        x = custom_ops.batch