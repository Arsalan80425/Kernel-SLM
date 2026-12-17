import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv_transpose_scale_batchnorm_avgpool_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var, const float* num_batches_tracked,
    float* output, int N, int C, int D, int H, int W, int kernel_size, float scale_factor,
    float eps, float momentum, float* workspace, size_t workspace_size
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int input_stride = D * H * W;
    int output_stride = kernel_size * kernel_size * kernel_size;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < kernel_size; d += blockDim.x) {
        for (int h = threadIdx.y; h < kernel_size; h += blockDim.y) {
            for (int w = threadIdx.z; w < kernel_size; w += blockDim.z) {
                int input_idx = n * C * input_stride + threadIdx.y * input_stride + threadIdx.z;
                sum += input[input_idx];
            }
        }
    }

    sum = block_reduce_sum(sum);

    float mean = sum / (kernel_size * kernel_size * kernel_size);
    float var = (sum * sum) / (kernel_size * kernel_size * kernel_size) - mean * mean;
    float inv_std = rsqrtf(var + eps);

    float scaled_mean = mean * scale_factor;
    float scaled_inv_std = inv_std * scale_factor;

    float batchnorm_weight = scaled_inv_std * sqrtf(momentum * running_var[n] + (1 - momentum) * running_mean[n]);
    float batchnorm_bias = scaled_mean * batchnorm_weight + bias[n];

    output[n] = batchnorm_weight * batchnorm_bias;
}

torch::Tensor fused_conv_transpose_scale_batchnorm_avgpool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor num_batches_tracked,
    float scale_factor, float eps, float momentum
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C, 1, 1, 1}, input.options());

    int kernel_size = weight.size(2);
    int block_size = 16;
    dim3 grid(N);
    dim3 block(block_size, block_size, block_size);

    auto workspace = c10::cuda::CUDACachingAllocator::get()->allocate(1024 * 1024);

    fused_conv_transpose_scale_batchnorm_avgpool_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        num_batches_tracked.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W, kernel_size, scale_factor, eps, momentum,
        workspace.get(),
        workspace.size()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_scale_batchnorm_avgpool_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor num_batches_tracked,
    float scale_factor, float eps, float momentum
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_scale_batchnorm_avgpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        return fused_ops.fused_conv_transpose_scale_batchnorm_avgpool_cuda(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.num_batches_tracked,
            self.scale_factor, self.batch_norm.eps, self.batch_norm.momentum
        )