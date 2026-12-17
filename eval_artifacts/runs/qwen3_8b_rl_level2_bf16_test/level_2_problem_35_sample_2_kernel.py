import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(val);
}

__device__ __forceinline__ float hardswish(float x) {
    float x1 = fmaxf(0.0f, x + 3.0f);
    return x * fminf(1.0f, x1 / 6.0f);
}

__device__ __forceinline__ float mish(float x) {
    float sp = log1pf(expf(x));
    return x * tanhf(sp);
}

__global__ void fused_ops_kernel(
    const float* input,
    float subtract_value,
    float* output,
    int N,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Calculate output indices
    const int n = idx / (C * H_out * W_out);
    const int c = (idx / (H_out * W_out)) % C;
    const int h_out = (idx / W_out) % H_out;
    const int w_out = idx % W_out;

    // Calculate input window for convolution
    const int h_in_start = h_out * 2;
    const int w_in_start = w_out * 2;
    float max_val = -INFINITY;

    // Compute max in 2x2 window
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int h_in = h_in_start + i;
            const int w_in = w_in_start + j;
            const int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    // Apply fused operations
    float val = block_reduce_max(max_val);
    val = hardswish(val - subtract_value);
    val = mish(val);

    const int output_idx = n * C * H_out * W_out + c * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    float subtract_value,
    int kernel_size
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    const int N = input.size(0);
    const int C = input.size(1);
    const int H_in = input.size(2);
    const int W_in = input.size(3);
    const int H_out = H_in / kernel_size;
    const int W_out = W_in / kernel_size;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    const int num_elements = N * C * H_out * W_out;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        subtract_value,
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(x, self.subtract_value, self.pool.kernel_size[0])