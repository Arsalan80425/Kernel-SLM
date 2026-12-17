import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused Conv3d + Softmax + MaxPool3d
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

__global__ void conv_softmax_maxpool3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int pool_kernel_d, int pool_kernel_h, int pool_kernel_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w,
    int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w
) {
    int linear_idx = blockIdx.x;
    int b = linear_idx / (out_channels * output_d * output_h * output_w);
    int c_out = (linear_idx / (output_d * output_h * output_w)) % out_channels;
    int d_out = (linear_idx / (output_h * output_w)) % output_d;
    int h_out = (linear_idx / output_w) % output_h;
    int w_out = linear_idx % output_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_out * stride_d - padding_d + kd;
        if (d_in < 0 || d_in >= input_d) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - padding_h + kh;
            if (h_in < 0 || h_in >= input_h) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - padding_w + kw;
                if (w_in < 0 || w_in >= input_w) continue;

                float val = 0.0f;
                for (int c_in = 0; c_in < in_channels; ++c_in) {
                    int input_idx = b * in_channels * input_d * input_h * input_w +
                                   c_in * input_d * input_h * input_w +
                                   d_in * input_h * input_w +
                                   h_in * input_w +
                                   w_in;
                    val += input[input_idx] * weight[c_in * out_channels + c_out] + bias[c_out];
                }
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_out * stride_d - padding_d + kd;
        if (d_in < 0 || d_in >= input_d) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - padding_h + kh;
            if (h_in < 0 || h_in >= input_h) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - padding_w + kw;
                if (w_in < 0 || w_in >= input_w) continue;

                float val = 0.0f;
                for (int c_in = 0; c_in < in_channels; ++c_in) {
                    int input_idx = b * in_channels * input_d * input_h * input_w +
                                   c_in * input_d * input_h * input_w +
                                   d_in * input_h * input_w +
                                   h_in * input_w +
                                   w_in;
                    val += input[input_idx] * weight[c_in * out_channels + c_out] + bias[c_out];
                }
                sum += expf(val - max_val);
            }
        }
    }

    float softmax_val = sum > 0.0f ? expf(val - max_val) / sum : 0.0f;

    int pool_start_d = d_out * pool_stride_d;
    int pool_start_h = h_out * pool_stride_h;
    int pool_start_w = w_out * pool_stride_w;

    float max_pool_val = -INFINITY;
    for (int kd = 0; kd < pool_kernel_d; ++kd) {
        int pool_d = pool_start_d + kd;
        if (pool_d >= output_d) break;

        for (int kh = 0; kh < pool_kernel_h; ++kh) {
            int pool_h = pool_start_h + kh;
            if (pool_h >= output_h) break;

            for (int kw = 0; kw < pool_kernel_w; ++kw) {
                int pool_w = pool_start_w + kw;
                if (pool_w >= output_w) break;

                int output_idx = b * out_channels * output_d * output_h * output_w +
                                 c_out * output_d * output_h * output_w +
                                 pool_d * output_h * output_w +
                                 pool_h * output_w +
                                 pool_w;
                output[output_idx] = softmax_val;
            }
        }
    }
}

torch::Tensor conv_softmax_maxpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);
    int out_channels = weight.size(0);
    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int output_d = (input_d + 2 * padding - kernel_d) / stride + 1;
    int output_h = (input_h + 2 * padding - kernel_h) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_w) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_d, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_softmax_maxpool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        padding, padding, padding,
        pool_kernel_size, pool_kernel_size, pool_kernel_size,
        stride, stride, stride,
        input_d, input_h, input_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_softmax_maxpool3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int pool_kernel_size,
    int stride,
    int padding
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_softmax_maxpool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size
        pool_kernel_size = self.pool1.kernel_size
        stride = self.conv.stride
        padding = self.conv.padding
        return conv_ext.conv_softmax_maxpool3d_cuda(x, self.conv.weight, self.conv.bias, kernel_size, pool_kernel_size, stride, padding)