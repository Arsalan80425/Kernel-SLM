```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused convolution, max pooling, and sum reduction
source = """
#include <torch/extension.h>

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__global__ void fused_conv_max_pool_kernel(const float* input, float* output, 
                                           int C, int D, int H, int W, 
                                           int kernel_d, int kernel_h, int kernel_w, 
                                           int stride_d, int stride_h, int stride_w) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int d_out = blockIdx.z;

    const int start_d = d_out * stride_d;
    const int end_d = min(start_d + kernel_d, D);
    const int d_in_start = start_d;
    const int d_in_end = end_d;

    const int start_h = d_out * stride_h;
    const int end_h = min(start_h + kernel_h, H);
    const int h_in_start = start_h;
    const int h_in_end = end_h;

    const int start_w = d_out * stride_w;
    const int end_w = min(start_w + kernel_w, W);
    const int w_in_start = start_w;
    const int w_in_end = end_w;

    float max_val = -INFINITY;
    for (int d_in = d_in_start; d_in < d_in_end; ++d_in) {
        for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
            for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                const int input_idx = n * C * D * H * W + 
                                      c * D * H * W + 
                                      d_in * H * W + 
                                      h_in * W + 
                                      w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    const int output_idx = n * C + c;
    output[output_idx] = max_val;
}

__global__ void sum_kernel(const float* input, float* output, int sum_dim, 
                           int N, int C, int D, int H, int W) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    const int n = idx / C;
    const int c = idx % C;

    float sum_val = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                const int input_idx = n * C * D * H * W + 
                                      c * D * H * W + 
                                      d * H * W + 
                                      h * W + 
                                      w;
                sum_val += input[input_idx];
            }
        }
    }

    const int output_idx = n * C + c;
    output[output_idx] = sum_val;
}

__global__ void fused_conv_max_pool_sum_kernel(const float* input, float* output, 
                                               int C, int D, int H, int W, 
                                               int kernel_d, int kernel_h, int kernel_w, 
                                               int stride_d, int stride_h, int stride_w) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int d_out = blockIdx.z;

    const int start_d = d_out * stride_d;
    const int end_d = min(start_d + kernel_d, D);
    const int d_in_start = start_d;
    const int d_in_end = end_d;

    const int start_h = d_out * stride_h;
    const int end_h = min(start_h + kernel_h, H);
    const int h_in_start = start_h;
    const int h_in_end = end_h;

    const int start_w = d_out * stride_w;
    const int end_w = min(start_w + kernel_w, W);
    const int w_in_start = start_w;
    const int w_in_end = end_w;

    float max_val = -INFINITY;
    for (int d_in = d_in_start; d_in < d_in_end; ++d_in) {
        for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
            for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                const int input_idx = n * C * D * H * W + 
                                      c * D * H * W + 
                                      d_in * H * W + 
                                      h_in * W + 
                                      w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    const int output_idx = n * C + c;
    output[output_idx] = max_val;
}

torch::Tensor fused_conv_max_pool_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, 
                                       int stride_d, int stride_h, int stride_w) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int D_out = (D - kernel_d) / stride_d + 1;
    const int H_out = (H - kernel_h) / stride_h + 1;
    const int W_out = (W - kernel_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    const dim3 grid(N, C);
    const dim3 block(1);
    const int num_blocks = N * C;

    fused_conv_max_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        C, D, H, W, kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w
    );

    return output;
}

torch::Tensor sum_cuda(torch::Tensor input, int sum_dim) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    torch::Tensor output = torch::empty({N, C}, input.options());

    const int num_elements = N * C;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), sum_dim,
        N, C, D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_max_pool_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, 
                                       int stride_d, int stride_h, int stride_w);
torch::Tensor sum_cuda(torch::Tensor input, int sum_dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_max_pool_cuda', 'sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        stride = self.max_pool.stride
        x = fused_ops.fused_conv_max_pool_cuda(x, kernel_size[0], kernel_size[1], kernel_size