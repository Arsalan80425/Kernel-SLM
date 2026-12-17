```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAMathCompat.h>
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

    val = (threadIdx.x < (blockDim.x / WARP_SIZE)) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_avg_pool_conv_clamp_softmax_scale_kernel(
    const float* input, float* output, const float* scale,
    int batch_size, int in_channels, int d, int h, int w,
    int kernel_size, int stride, int padding, int output_padding,
    int pool_kernel_size, float clamp_min, float clamp_max,
    int out_channels
) {
    int idx = blockIdx.x;
    int b = idx / in_channels;
    int c = idx % in_channels;

    if (b >= batch_size || c >= in_channels) return;

    // Avg Pool
    int pool_d = (d + 2 * padding - pool_kernel_size) / stride + 1;
    int pool_h = (h + 2 * padding - pool_kernel_size) / stride + 1;
    int pool_w = (w + 2 * padding - pool_kernel_size) / stride + 1;

    // ConvTranspose
    int conv_d = pool_d * stride - 2 * padding + output_padding;
    int conv_h = pool_h * stride - 2 * padding + output_padding;
    int conv_w = pool_w * stride - 2 * padding + output_padding;

    // Compute kernel offset
    int kernel_d = (pool_d - 1) * stride + padding;
    int kernel_h = (pool_h - 1) * stride + padding;
    int kernel_w = (pool_w - 1) * stride + padding;

    // Compute output indices
    int out_d = blockIdx.y;
    int out_h = blockIdx.z;
    int out_w = threadIdx.x;

    if (out_d >= conv_d || out_h >= conv_h || out_w >= conv_w) return;

    float sum = 0.0f;

    for (int pd = 0; pd < pool_kernel_size; ++pd) {
        int in_d = out_d * stride - padding + pd;
        if (in_d < 0 || in_d >= d) continue;

        for (int ph = 0; ph < pool_kernel_size; ++ph) {
            int in_h = out_h * stride - padding + ph;
            if (in_h < 0 || in_h >= h) continue;

            for (int pw = 0; pw < pool_kernel_size; ++pw) {
                int in_w = out_w * stride - padding + pw;
                if (in_w < 0 || in_w >= w) continue;

                int input_idx = b * in_channels * d * h * w +
                                c * d * h * w +
                                in_d * h * w +
                                in_h * w +
                                in_w;

                sum += input[input_idx];
            }
        }
    }

    // Clamp
    sum = fmaxf(clamp_min, fminf(sum / (float)(pool_kernel_size*pool_kernel_size*pool_kernel_size), clamp_max));

    // Softmax
    float max_val = -INFINITY;
    float sum_exp = 0.0f;

    for (int pd = 0; pd < pool_kernel_size; ++pd) {
        int in_d = out_d * stride - padding + pd;
        if (in_d < 0 || in_d >= d) continue;

        for (int ph = 0; ph < pool_kernel_size; ++ph) {
            int in_h = out_h * stride - padding + ph;
            if (in_h < 0 || in_h >= h) continue;

            for (int pw = 0; pw < pool_kernel_size; ++pw) {
                int in_w = out_w * stride - padding + pw;
                if (in_w < 0 || in_w >= w) continue;

                int input_idx = b * in_channels * d * h * w +
                                c * d * h * w +
                                in_d * h * w +
                                in_h * w +
                                in_w;

                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
                sum_exp += expf(val - max_val);
            }
        }
    }

    float softmax = sum_exp > 0.0f ? expf(sum_exp - max_val) / sum_exp : 0.0f;

    // Scale
    output[idx * conv_d * conv_h * conv_w + out_d * conv_h * conv_w + out_h * conv_w + out_w] =
        softmax * scale[0];
}

torch::Tensor fused_avg_pool_conv_clamp_softmax_scale_cuda(
    torch::Tensor input, torch::Tensor scale,
    int kernel_size, int stride, int padding, int output_padding,
    int pool_kernel_size, float clamp_min, float clamp_max,
    int out_channels
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int d = input.size(2);
    int h = input.size(3);
    int w = input.size(4);

    int conv_d = ((d + 2 * padding - pool_kernel_size) / stride + 1) * stride - 2 * padding + output_padding;
    int conv_h = ((h + 2 * padding - pool_kernel_size) / stride + 1) * stride - 2 * padding + output_padding;
    int conv_w = ((w + 2 * padding - pool_kernel_size) / stride + 1) * stride - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, out_channels, conv_d, conv_h, conv_w}, input.options());

    int num_blocks = batch_size * in_channels;
    dim3 grid(num_blocks, conv_d, conv_h);
    dim3 block(conv_w);

    fused_avg_pool_conv_clamp_softmax_scale_kernel<<<grid, block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), scale.data_ptr<float>(),
        batch_size, in_channels, d, h, w,
        kernel_size, stride, padding, output_padding,
        pool_kernel_size, clamp_min, clamp_max, out_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_avg_pool_conv_clamp_softmax_scale_cuda(
    torch::Tensor input, torch::Tensor scale,
    int kernel_size, int stride, int padding, int output_padding,
    int pool_kernel_size, float clamp_min, float clamp_max,
    int out_channels
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_avg_pool_conv_clamp_softmax_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

    def forward(self