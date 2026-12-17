import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d, multiplication, instance normalization, clamp, and max reduction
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

__global__ void conv_mul_inst_norm_clamp_max_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out, int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W, int pad_D, int pad_H, int pad_W,
    float clamp_min, float clamp_max, float* multiplier, int multiplier_size
) {
    int n = blockIdx.x;
    int c_out = blockIdx.y;
    int d_out = blockIdx.z;

    int input_offset = n * C_in * D_in * H_in * W_in;
    int output_offset = n * C_out * D_out * H_out * W_out;

    float max_val = -INFINITY;

    for (int d_in = d_out * stride_D - pad_D; d_in < (d_out + 1) * stride_D - pad_D; d_in += stride_D) {
        for (int h_in = d_out * stride_H - pad_H; h_in < (d_out + 1) * stride_H - pad_H; h_in += stride_H) {
            for (int w_in = d_out * stride_W - pad_W; w_in < (d_out + 1) * stride_W - pad_W; w_in += stride_W) {
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = input_offset + d_in * H_in * W_in + h_in * W_in + w_in;
                    float val = input[input_idx];

                    // Convolution
                    float sum = 0.0f;
                    for (int kd = 0; kd < kernel_D; ++kd) {
                        for (int kh = 0; kh < kernel_H; ++kh) {
                            for (int kw = 0; kw < kernel_W; ++kw) {
                                int c_in_idx = (c_out * kernel_D + kd) * kernel_H * kernel_W + (kh * kernel_W + kw);
                                if (c_in_idx < C_in) {
                                    int input_sub_idx = input_offset + (d_in + kd) * H_in * W_in + (h_in + kh) * W_in + (w_in + kw);
                                    sum += val * weight[c_out * C_in * kernel_D * kernel_H * kernel_W + c_in_idx];
                                }
                            }
                        }
                    }

                    // Apply bias
                    sum += bias[c_out];

                    // Apply multiplier
                    sum *= multiplier[c_out];

                    // Clamp
                    sum = fmaxf(fminf(sum, clamp_max), clamp_min);

                    // Apply multiplier again
                    sum *= multiplier[c_out];

                    // Update max
                    max_val = block_reduce_max(max_val, sum);
                }
            }
        }
    }

    if (threadIdx.x == 0) {
        output[output_offset + c_out * D_out * H_out * W_out + d_out * H_out * W_out] = max_val;
    }
}

torch::Tensor conv_mul_inst_norm_clamp_max_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor multiplier, float clamp_min, float clamp_max
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int D_out = (D_in - kernel_D + 1) / 1;
    int H_out = (H_in - kernel_H + 1) / 1;
    int W_out = (W_in - kernel_W + 1) / 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    dim3 grid(N, C_out, D_out);
    dim3 block(256);

    conv_mul_inst_norm_clamp_max_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out, kernel_D, kernel_H, kernel_W,
        1, 1, 1, 0, 0, 0,
        clamp_min, clamp_max,
        multiplier.const_data_ptr<float>(),
        multiplier.numel()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_mul_inst_norm_clamp_max_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor multiplier, float clamp_min, float clamp_max);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_mul_inst_norm_clamp_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return conv_ext.conv_mul_inst_norm_clamp_max_cuda(
            x, self.conv.weight, self.conv.bias,
            self.multiplier, self.clamp_min, self.clamp_max
        )