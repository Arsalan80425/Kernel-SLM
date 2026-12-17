import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3d + GroupNorm + Mean
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, WARP_SIZE);
    }
    return val;
}

__global__ void fused_conv_groupnorm_mean_kernel(
    const float* input, const float* weight, const float* bias,
    const float* gamma, const float* beta, float* output,
    int N, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation,
    int groups, float eps
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    int C_total = C * D_in * H_in * W_in;
    int C_out_total = C * D_out * H_out * W_out;

    float sum = 0.0f;

    for (int c = threadIdx.x; c < C_total; c += blockDim.x) {
        int c_in = c % C;
        int spatial_idx = c / C;

        int d_in = spatial_idx / (H_in * W_in);
        int hw = spatial_idx % (H_in * W_in);
        int h_in = hw / W_in;
        int w_in = hw % W_in;

        // Conv3d forward pass
        int d_out_start = d_in + 1 - kernel_size;
        int h_out_start = h_in + 1 - kernel_size;
        int w_out_start = w_in + 1 - kernel_size;

        float val = 0.0f;
        for (int kd = 0; kd < kernel_size; ++kd) {
            int d_out = d_out_start + kd;
            if (d_out < 0 || d_out >= D_out) continue;
            for (int kh = 0; kh < kernel_size; ++kh) {
                int h_out = h_out_start + kh;
                if (h_out < 0 || h_out >= H_out) continue;
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int w_out = w_out_start + kw;
                    if (w_out < 0 || w_out >= W_out) continue;

                    int d_in_ = d_out * stride + kd;
                    int h_in_ = h_out * stride + kh;
                    int w_in_ = w_out * stride + kw;

                    if (d_in_ < 0 || d_in_ >= D_in || h_in_ < 0 || h_in_ >= H_in || w_in_ < 0 || w_in_ >= W_in) continue;

                    int input_idx = batch_idx * C_in * D_in * H_in * W_in +
                                    c_in * D_in * H_in * W_in +
                                    d_in_ * H_in * W_in +
                                    h_in_ * W_in +
                                    w_in_;
                    val += input[input_idx];
                }
            }
        }

        // GroupNorm computation
        int c_out = c_in / D_out / H_out / W_out;
        int c_out_in_group = c_in % D_out % H_out % W_out;

        float mean = 0.0f;
        float var = 0.0f;
        for (int i = 0; i < kernel_size * kernel_size * kernel_size; ++i) {
            int d_out_ = (i / (kernel_size * kernel_size));
            int h_out_ = (i / kernel_size) % kernel_size;
            int w_out_ = i % kernel_size;

            int d_in_ = d_out_ * stride + kd;
            int h_in_ = h_out_ * stride + kh;
            int w_in_ = w_out_ * stride + kw;

            if (d_in_ < 0 || d_in_ >= D_in || h_in_ < 0 || h_in_ >= H_in || w_in_ < 0 || w_in_ >= W_in) continue;

            int input_idx = batch_idx * C_in * D_in * H_in * W_in +
                            c_in * D_in * H_in * W_in +
                            d_in_ * H_in * W_in +
                            h_in_ * W_in +
                            w_in_;
            float val = input[input_idx];

            mean += val;
            var += val * val;
        }

        mean /= (kernel_size * kernel_size * kernel_size);
        var = (var / (kernel_size * kernel_size * kernel_size)) - (mean * mean);

        float std = sqrtf(var + eps);

        float normalized = (val - mean) / std;

        // Apply affine transform
        normalized *= gamma[c_out * groups + c_out_in_group];
        normalized += beta[c_out * groups + c_out_in_group];

        sum += normalized;
    }

    // Warp-level reduction
    float warp_sum = warp_reduce_sum(sum);

    // Block-level reduction
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    if (lane == 0) {
        shared[wid] = warp_sum;
    }
    __syncthreads();

    if (wid == 0) {
        warp_sum = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
        warp_sum = warp_reduce_sum(warp_sum);
        if (lane == 0) {
            output[batch_idx] = warp_sum / C_out_total;
        }
    }
}

torch::Tensor fused_conv_groupnorm_mean_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta, int kernel_size, int stride, int padding, int dilation,
    int groups, float eps
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int D_out = (D_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, 1}, input.options());

    int C_out = C_in;
    int C_total = C_out * D_out * H_out * W_out;

    dim3 grid(N);
    dim3 block(256);

    fused_conv_groupnorm_mean_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, stride, padding, dilation,
        groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_groupnorm_mean_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor gamma, torch::Tensor beta, int kernel_size, int stride, int padding, int dilation,
    int groups, float eps
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_groupnorm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_conv_groupnorm_mean_cuda(
            x, self.conv.weight, self.conv.bias,
            self.group_norm.weight, self.group_norm.bias,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0], self.conv.dilation[0],
            self.group_norm.num_groups, self.group_norm.eps
        )