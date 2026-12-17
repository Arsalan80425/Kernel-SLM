```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for ConvTranspose3d, ReLU, and GroupNorm
source = """
#include <torch/extension.h>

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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void conv_transpose_relu_group_norm_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int groups, float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int c_in = c_out % groups;
    int g = c_out / groups;

    int d_start = d_out * stride_d - pad_d;
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_size_h; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                float val = input[input_idx] * weight[g * C_in * kernel_size_d * kernel_size_h * kernel_size_w + 
                                                  c_in * kernel_size_d * kernel_size_h * kernel_size_w + 
                                                  kd * kernel_size_h * kernel_size_w + 
                                                  kh * kernel_size_w + 
                                                  kw];
                sum += val;
            }
        }
    }

    float val = sum * bias[g * C_out + c_out] if bias else sum;
    val = fmaxf(0.0f, val);

    int output_idx = n * C_out * D_out * H_out * W_out +
                     g * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;

    float mean = block_reduce_sum(val) / kernel_size_d / kernel_size_h / kernel_size_w;
    float var = block_reduce_sum((val - mean) * (val - mean)) / kernel_size_d / kernel_size_h / kernel_size_w;
    float inv_std = rsqrtf(var + eps);

    float normalized = (val - mean) * inv_std;
    normalized *= gamma[g * C_out + c_out];
    normalized += beta[g * C_out + c_out];

    output[output_idx] = normalized;
}

torch::Tensor conv_transpose_relu_group_norm_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int groups, float eps
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in - 1) * stride_d + kernel_size_d - 2 * pad_d;
    int H_out = (H_in - 1) * stride_h + kernel_size_h - 2 * pad_h;
    int W_out = (W_in - 1) * stride_w + kernel_size_w - 2 * pad_w;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_relu_group_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>() if bias.defined() else nullptr,
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_group_norm_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int groups, float eps
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self