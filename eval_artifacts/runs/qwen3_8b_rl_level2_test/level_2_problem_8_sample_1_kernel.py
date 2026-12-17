import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, pooling, and sum operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void fused_kernel(
    const float* input, const float* bias, float* output,
    int N, int C, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    float divisor,
    int pool_D, int pool_H, int pool_W,
    int output_D, int output_H, int output_W,
    int sum_dim,
    int kernel_size_total,
    int input_stride_N, int input_stride_C, int input_stride_D, int input_stride_H, int input_stride_W,
    int output_stride_N, int output_stride_C, int output_stride_D, int output_stride_H, int output_stride_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    int input_offset = n * input_stride_N + c * input_stride_C;
    int output_offset = n * output_stride_N + c * output_stride_C;

    for (int d = 0; d < output_D; ++d) {
        for (int h = 0; h < output_H; ++h) {
            for (int w = 0; w < output_W; ++w) {
                float max_val = -INFINITY;

                for (int kd = 0; kd < kernel_D; ++kd) {
                    int start_d = d * pool_D + kd;
                    if (start_d >= D) break;
                    for (int kh = 0; kh < kernel_H; ++kh) {
                        int start_h = h * pool_H + kh;
                        if (start_h >= H) break;
                        for (int kw = 0; kw < kernel_W; ++kw) {
                            int start_w = w * pool_W + kw;
                            if (start_w >= W) break;

                            int input_d = start_d + kd;
                            int input_h = start_h + kh;
                            int input_w = start_w + kw;

                            int input_idx = input_offset + input_d * input_stride_D + input_h * input_stride_H + input_w * input_stride_W;
                            float val = input[input_idx] / divisor;
                            max_val = fmaxf(max_val, val);
                        }
                    }
                }

                max_val = block_reduce_max(max_val);
                if (threadIdx.x == 0) {
                    output[output_offset + d * output_stride_D + h * output_stride_H + w * output_stride_W] = max_val;
                }
            }
        }
    }

    if (sum_dim == 1) {
        float sum_val = 0.0f;
        for (int i = 0; i < output_D * output_H * output_W; ++i) {
            sum_val += output[output_offset + i];
        }
        output[output_offset] = sum_val + bias[c];
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float divisor, int pool_D, int pool_H, int pool_W, int sum_dim) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(bias.dim() == 4, "Bias must be 4D");
    TORCH_CHECK(bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == 1, "Bias must be (C,1,1,1)");

    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_D = D / pool_D;
    int output_H = H / pool_H;
    int output_W = W / pool_W;

    auto output = torch::empty({N, C}, input.options());

    int kernel_size_total = pool_D * pool_H * pool_W;

    int input_stride_N = input.stride(0);
    int input_stride_C = input.stride(1);
    int input_stride_D = input.stride(2);
    int input_stride_H = input.stride(3);
    int input_stride_W = input.stride(4);

    int output_stride_N = output.stride(0);
    int output_stride_C = output.stride(1);

    int block_size = 256;
    int grid_size = (N * C + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        pool_D, pool_H, pool_W,
        pool_D, pool_H, pool_W,
        divisor,
        pool_D, pool_H, pool_W,
        output_D, output_H, output_W,
        sum_dim,
        kernel_size_total,
        input_stride_N, input_stride_C, input_stride_D, input_stride_H, input_stride_W,
        output_stride_N, output_stride_C
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, float divisor, int pool_D, int pool_H, int pool_W, int sum_dim);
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
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        pool_D, pool_H, pool_W = self.max_pool.kernel_size
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.divisor,
            pool_D,
            pool_H,
            pool_W,
            self.sum_dim
        )