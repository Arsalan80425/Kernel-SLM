import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, scaling, tanh, bias, and sigmoid
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* scaling,
    const float* bias,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    int dilation_d,
    int dilation_h,
    int dilation_w,
    int output_d,
    int output_h,
    int output_w
) {
    const int output_idx = blockIdx.x;
    const int n = output_idx / (output_d * output_h * output_w);
    const int d = (output_idx / (output_h * output_w)) % output_d;
    const int h = (output_idx / output_w) % output_h;
    const int w = output_idx % output_w;

    const int input_d_start = d * stride_d - pad_d;
    const int input_h_start = h * stride_h - pad_h;
    const int input_w_start = w * stride_w - pad_w;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        const int input_d = input_d_start + kd * dilation_d;
        if (input_d < 0 || input_d >= D) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            const int input_h = input_h_start + kh * dilation_h;
            if (input_h < 0 || input_h >= H) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                const int input_w = input_w_start + kw * dilation_w;
                if (input_w < 0 || input_w >= W) continue;

                const int input_idx = n * C * D * H * W +
                                      (input_d * H + input_h) * W +
                                      input_w;
                const int weight_idx = (kd * kernel_h + kh) * kernel_w + kw;
                sum_val += input[input_idx] * weight[weight_idx];
            }
        }
    }

    max_val = block_reduce_max(max_val);
    const float exp_val = expf(sum_val - max_val);
    const float tanh_val = 2.0f * exp_val / (1.0f + exp_val) - 1.0f;

    const float scaled_val = tanh_val * scaling[n * C + d * H + h * W];
    output[output_idx] = 1.0f / (1.0f + expf(-scaled_val * bias[n * C + d * H + h * W]));
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor scaling,
    torch::Tensor bias,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    int dilation_d,
    int dilation_h,
    int dilation_w
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int output_d = (D + 2 * pad_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    const int output_h = (H + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    const int output_w = (W + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C, output_d, output_h, output_w}, input.options());

    const dim3 block(256);
    const dim3 grid(N * output_d * output_h * output_w);

    fused_ops_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        scaling.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        dilation_d, dilation_h, dilation_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor scaling, torch::Tensor bias, 
                             int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, 
                             int pad_d, int pad_h, int pad_w, int dilation_d, int dilation_h, int dilation_w);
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
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.scaling_factor,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.kernel_size[2],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.stride[2],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.padding[2],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.conv.dilation[2]
        )