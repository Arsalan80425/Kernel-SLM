import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + min + sum + GELU + add bias
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_min(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_min(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : INFINITY;
    return warp_reduce_min(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(v);
}

__global__ void conv_transpose_min_sum_gelu_add_bias_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int B, int C, int H, int W, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int pad_h, int pad_w, int output_padding_h, int output_padding_w
) {
    const int n = blockIdx.z;
    const int c = blockIdx.y;
    const int h_out = blockIdx.x;

    const int H_in = (h_out - output_padding_h - pad_h) / stride_h + 1;
    const int W_in = (h_out - output_padding_h - pad_h) / stride_h + 1;

    const float* input_ptr = input + n * C * H * W;
    const float* weight_ptr = weight + c * kernel_h * kernel_w;
    const float* bias_ptr = bias;

    float min_val = INFINITY;

    for (int i = threadIdx.x; i < H_in; i += blockDim.x) {
        for (int j = threadIdx.y; j < W_in; j += blockDim.y) {
            int h_in = i * stride_h - pad_h;
            int w_in = j * stride_w - pad_w;
            if (h_in >= 0 && w_in >= 0 && h_in < H && w_in < W) {
                float val = 0.0f;
                for (int kh = 0; kh < kernel_h; ++kh) {
                    for (int kw = 0; kw < kernel_w; ++kw) {
                        int h_in_k = h_in + kh;
                        int w_in_k = w_in + kw;
                        if (h_in_k >= 0 && w_in_k >= 0 && h_in_k < H && w_in_k < W) {
                            val += input_ptr[h_in_k * W + w_in_k];
                        }
                    }
                }
                val *= weight_ptr[kh * kernel_w + kw];
                min_val = fminf(min_val, val);
            }
        }
    }

    min_val = block_reduce_min(min_val);
    if (threadIdx.x == 0) {
        output[n * C * H_out + c * H_out + h_out] = min_val;
    }

    __shared__ float sum_val;
    sum_val = block_reduce_sum(min_val);
    if (threadIdx.x == 0) {
        output[n * C * H_out + c * H_out + h_out] = sum_val;
    }

    float gelu = 0.5f * sum_val * (1.0f + tanhf(0.7978845608f * (sum_val + 0.044715f * sum_val * sum_val * sum_val)));
    output[n * C * H_out + c * H_out + h_out] = gelu + bias_ptr[0];
}

torch::Tensor conv_transpose_min_sum_gelu_add_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, int output_padding_h, int output_padding_w
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H - pad_h) / stride_h + output_padding_h + 1;
    int W_out = (W - pad_w) / stride_w + output_padding_w + 1;

    auto output = torch::empty({B, C, H_out, W_out}, input.options());

    dim3 grid(B, C, H_out);
    dim3 block(32, 16);

    conv_transpose_min_sum_gelu_add_bias_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_min_sum_gelu_add_bias_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, int output_padding_h, int output_padding_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_min_sum_gelu_add_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_ext.conv_transpose_min_sum_gelu_add_bias_cuda(
            x, self.conv_transpose.weight, self.bias,
            self.conv_transpose.kernel_size[0], self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0], self.conv_transpose.stride[1],
            self.conv_transpose.padding[0], self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0], self.conv_transpose.output_padding[1]
        )