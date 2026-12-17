import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernels for ConvTranspose3d, MaxPool3d, Softmax, Subtract, Swish, and Max operations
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

__global__ void softmax_max_kernel(const float* input, float* output, int input_stride, float* subtract, int N, int C, int H, int W) {
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    const int input_stride = N * C * H * W;
    const int output_stride = N * H * W;

    const int n = blockIdx.x / output_stride;
    const int hw = blockIdx.x % output_stride;
    const int h = hw / W;
    const int w = hw % W;

    float max_val = -INFINITY;
    float sum = 0.0f;

    // First pass: find max and sum
    for (int c = tid; c < C; c += blockDim.x) {
        const int idx = n * input_stride + c * H * W + h * W + w;
        const float val = input[idx];
        max_val = fmaxf(max_val, val);
        sum += val;
    }

    max_val = block_reduce_sum(max_val);
    sum = block_reduce_sum(sum);

    if (lane_id == 0) {
        const float inv_sum = 1.0f / sum;
        const float subtract_val = subtract[n];
        const float threshold = 1e-6f;

        // Second pass: compute softmax and apply operations
        for (int c = warp_id; c < C; c += blockDim.x) {
            const int idx = n * input_stride + c * H * W + h * W + w;
            const float val = input[idx];
            const float soft = expf((val - max_val) * inv_sum);
            const float swish = soft * sigmoidf(soft - subtract_val);
            output[idx] = (swish > threshold) ? swish : 0.0f;
        }

        // Third pass: compute max
        float max_swish = -INFINITY;
        for (int c = warp_id; c < C; c += blockDim.x) {
            const int idx = n * input_stride + c * H * W + h * W + w;
            max_swish = fmaxf(max_swish, output[idx]);
        }
        max_swish = block_reduce_sum(max_swish);
        if (lane_id == 0) {
            output[n * output_stride + h * W + w] = max_swish;
        }
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    torch::Tensor output = torch::empty({N, H, W}, input.options());

    const int block_size = 256;
    const int grid_size = N * H * W;

    softmax_max_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C,
        subtract.const_data_ptr<float>(),
        N,
        C,
        H,
        W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))  # Maintain parameter name for state_dict compatibility

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        return fused_ops.fused_ops_cuda(x, self.subtract)