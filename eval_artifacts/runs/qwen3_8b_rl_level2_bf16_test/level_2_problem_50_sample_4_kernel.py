import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Scale + AvgPool3d + Bias + Scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

__global__ void conv_transpose_scale_avg_pool_add_bias_scale_kernel(
    const float* input, const float* weight, float scale1, float* bias, 
    float scale2, float* output, 
    int N, int C, int D_in, int H_in, int W_in,
    int C_out, int D_kernel, int H_kernel, int W_kernel,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int D_out, int H_out, int W_out,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d_total, int stride_h_total, int stride_w_total,
    int input_stride_n, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_d, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder = remainder % (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input indices
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    // ConvTranspose3d computation
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        for (int kh = 0; kh < kernel_size_h; ++kh) {
            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int c_in = (c_out - 1) * C_out + c_out; // Assuming output channels are contiguous
                    int input_idx = n * input_stride_n + c_in * input_stride_c + d_in * input_stride_d + h_in * input_stride_h + w_in * input_stride_w;
                    float val = input[input_idx] * weight[kd * kernel_size_h * kernel_size_w + kh * kernel_size_w + kw];
                    sum += val;
                }
            }
        }
    }

    sum = block_reduce_sum(sum);

    // Apply scale1 and avg_pool
    float avg = sum / (kernel_size_d * kernel_size_h * kernel_size_w);
    avg *= scale1;

    // Add bias
    avg += bias[c_out];

    // Apply scale2 and write output
    int output_idx = n * output_stride_n + c_out * output_stride_c + d_out * output_stride_d + h_out * output_stride_h + w_out * output_stride_w;
    output[output_idx] = avg * scale2;
}

torch::Tensor conv_transpose_scale_avg_pool_add_bias_scale_cuda(
    torch::Tensor input, torch::Tensor weight, float scale1, torch::Tensor bias, float scale2
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int C_out = weight.size(0);
    int kernel_size_d = weight.size(2);
    int kernel_size_h = weight.size(3);
    int kernel_size_w = weight.size(4);
    int stride_d = weight.size(5);
    int stride_h = weight.size(6);
    int stride_w = weight.size(7);
    int padding_d = weight.size(8);
    int padding_h = weight.size(9);
    int padding_w = weight.size(10);

    // Calculate output dimensions
    int D_out = (D_in - 1) * stride_d - 2 * padding_d + kernel_size_d;
    int H_out = (H_in - 1) * stride_h - 2 * padding_h + kernel_size_h;
    int W_out = (W_in - 1) * stride_w - 2 * padding_w + kernel_size_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int input_stride_n = input.stride(0);
    int input_stride_c = input.stride(1);
    int input_stride_d = input.stride(2);
    int input_stride_h = input.stride(3);
    int input_stride_w = input.stride(4);

    int output_stride_n = output.stride(0);
    int output_stride_c = output.stride(1);
    int output_stride_d = output.stride(2);
    int output_stride_h = output.stride(3);
    int output_stride_w = output.stride(4);

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_scale_avg_pool_add_bias_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        scale1,
        bias.const_data_ptr<float>(),
        scale2,
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d_total, stride_h_total, stride_w_total,
        input_stride_n, input_stride_c, input_stride_d, input_stride_h, input_stride_w,
        output_stride_n, output_stride_c, output_stride_d, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_scale_avg_pool_add_bias_scale_cuda(
    torch::Tensor input, torch::Tensor weight, float scale1, torch::Tensor bias, float scale2
);
"""

# Compile and load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_scale_avg_pool_add_bias_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))

    def forward(self, x):
        return conv_ext.conv_transpose_scale_avg_pool_add_bias_scale_cuda(
            x, self.conv_transpose.weight, self.scale1, self.bias, self.scale2
        )