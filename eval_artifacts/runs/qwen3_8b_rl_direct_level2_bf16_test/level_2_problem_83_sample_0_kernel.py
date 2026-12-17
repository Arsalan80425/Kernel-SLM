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

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_min(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
    val = warp_reduce_min(val);
    return val;
}

__global__ void min_clamp_kernel(const float* input, float* output, float min_val, float max_val, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val = fminf(val, min_val);
        val = fmaxf(val, min_val);
        output[idx] = val;
    }
}

torch::Tensor min_clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    min_clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, max_val, num_elements);
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, int group_size) {
    TORCH_CHECK(x.dim() == 4, "Input must be 4D (N, C, D, H, W) after conv");
    int N = x.size(0);
    int C = x.size(1);
    int D = x.size(2);
    int H = x.size(3);
    int W = x.size(4);
    int channels_per_group = C / num_groups;

    auto output = torch::empty_like(x);
    int num_blocks = N * D * H * W;
    int threads_per_block = 256;
    int grid_size = (num_blocks + threads_per_block - 1) / threads_per_block;

    group_norm_kernel<<<grid_size, threads_per_block>>>(
        x.data_ptr<float>(),
        output.data_ptr<float>(),
        num_groups,
        channels_per_group,
        D,
        H,
        W,
        N,
        C
    );

    return output;
}

torch::Tensor conv3d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int kernel_size) {
    TORCH_CHECK(x.dim() == 5, "Input must be 5D (N, C, D, H, W)");
    TORCH_CHECK(weight.dim() == 5, "Weight must be 5D (C_out, C_in, D, H, W)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out,)");
    int N = x.size(0);
    int C_in = x.size(1);
    int D_in = x.size(2);
    int H_in = x.size(3);
    int W_in = x.size(4);
    int C_out = weight.size(0);
    int D_out = D_in - kernel_size + 1;
    int H_out = H_in - kernel_size + 1;
    int W_out = W_in - kernel_size + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, x.options());

    int num_blocks = N * C_out * D_out * H_out * W_out;
    int threads_per_block = 256;
    int grid_size = (num_blocks + threads_per_block - 1) / threads_per_block;

    conv3d_kernel<<<grid_size, threads_per_block>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_out,
        H_out,
        W_out,
        kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor group_norm_cuda(torch::Tensor x, int num_groups, int group_size);
torch::Tensor conv3d_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_clamp_cuda', 'group_norm_cuda', 'conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        x = custom_ops.conv3d_cuda(x, self.conv.weight, self.conv.bias, self.conv.kernel_size[0])
        x = custom_ops.group_norm_cuda(x, self.norm.num_groups, self.norm.num_channels_per_group)
        x = custom_ops.min_clamp_cuda(x, self.norm.eps, self.norm.eps)
        x = nn.functional.dropout(x, self.dropout.p, training=self.training)
        return x