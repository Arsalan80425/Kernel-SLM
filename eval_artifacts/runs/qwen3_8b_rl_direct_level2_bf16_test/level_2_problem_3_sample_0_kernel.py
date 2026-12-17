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

__global__ void fused_add_norm_pool_gelu_kernel(
    const float* input,
    const float* sum_weight,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float eps
) {
    int idx = blockIdx.x;
    int n = idx / (C * D * H * W);
    int rem = idx % (C * D * H * W);
    int c = rem / (D * H * W);
    rem = rem % (D * H * W);
    int d = rem / (H * W);
    rem = rem % (H * W);
    int h = rem / W;
    int w = rem % W;

    int start_d = d * stride_d - pad_d;
    int start_h = h * stride_h - pad_h;
    int start_w = w * stride_w - pad_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int dd = start_d + kd;
        if (dd < 0 || dd >= N) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int dh = start_h + kh;
            if (dh < 0 || dh >= N) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int dw = start_w + kw;
                if (dw < 0 || dw >= N) continue;
                int input_idx = ((dd * H + dh) * W + dw) * C + c;
                sum += input[input_idx];
            }
        }
    }

    float mean = block_reduce_sum(sum) / (kernel_d * kernel_h * kernel_w);
    float var = block_reduce_sum((sum - mean) * (sum - mean)) / (kernel_d * kernel_h * kernel_w);
    float inv_std = rsqrtf(var + eps);

    float normalized = (sum - mean) * inv_std;
    float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
    output[idx] = gelu + *sum_weight;
}

torch::Tensor fused_add_norm_pool_gelu_cuda(
    torch::Tensor input,
    torch::Tensor sum_weight,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float eps
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int total_elements = N * C * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_add_norm_pool_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        sum_weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        output_padding_d, output_padding_h, output_padding_w,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_add_norm_pool_gelu_cuda(
    torch::Tensor input,
    torch::Tensor sum_weight,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_add_norm_pool_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose.stride
        pad_d, pad_h, pad_w = self.conv_transpose.padding
        output_padding_d, output_padding_h, output_padding_w = self.conv_transpose.output_padding
        eps = self.norm.eps

        x = self.conv_transpose(x)
        x = fused_ops.fused_add_norm_pool_gelu_cuda(
            x,
            self.sum_weight,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            pad_d, pad_h, pad_w,
            output_padding_d, output_padding_h, output_padding_w,
            eps
        )
        return x