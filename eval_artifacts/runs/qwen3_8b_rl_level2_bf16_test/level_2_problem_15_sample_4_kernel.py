import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + BatchNorm + MeanSubtraction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void conv_transpose_batchnorm_mean_sub_kernel(
    const float* input, 
    const float* weight, 
    const float* bias,
    const float* running_mean, 
    const float* running_var, 
    float eps, 
    float* output,
    int N, int C_in, int D_in, H_in, W_in,
    int C_out, D_out, H_out, W_out,
    int kernel_d, kernel_h, kernel_w,
    int stride_d, stride_h, stride_w,
    int pad_d, pad_h, pad_w,
    int dilation_d, dilation_h, dilation_w
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_positions = N * D_out * H_out * W_out;
    if (tid >= total_positions) return;

    // Decompose tid into (n, d_out, h_out, w_out)
    int n = tid / (D_out * H_out * W_out);
    int remainder = tid % (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Compute output spatial start positions
    int d_start = d_out * stride_d - pad_d;
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    // Calculate output channel indices
    int c_out_start = 0;
    int c_out_end = C_out;
    int c_in_start = 0;
    int c_in_end = C_in;

    // Calculate sum for each input channel
    float total_sum = 0.0f;
    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        float sum = 0.0f;
        for (int kd = 0; kd < kernel_d; ++kd) {
            int d_in = d_start + kd * dilation_d;
            if (d_in < 0 || d_in >= D_in) continue;
            for (int kh = 0; kh < kernel_h; ++kh) {
                int h_in = h_start + kh * dilation_h;
                if (h_in < 0 || h_in >= H_in) continue;
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int w_in = w_start + kw * dilation_w;
                    if (w_in < 0 || w_in >= W_in) continue;

                    int input_idx = n * C_in * D_in * H_in * W_in +
                                   c_in * D_in * H_in * W_in +
                                   d_in * H_in * W_in +
                                   h_in * W_in +
                                   w_in;
                    sum += input[input_idx];
                }
            }
        }
        total_sum += sum;
    }

    // Apply weight, bias, normalization, and mean subtraction
    float sum = block_reduce_sum(total_sum);
    float mean = sum / (C_in * kernel_d * kernel_h * kernel_w);
    float inv_std = rsqrtf(running_var[n] + eps);

    for (int c_out = c_out_start; c_out < c_out_end; ++c_out) {
        int c_in = c_out;
        int output_idx = n * C_out * D_out * H_out * W_out +
                         c_out * D_out * H_out * W_out +
                         d_out * H_out * W_out +
                         h_out * W_out +
                         w_out;
        
        float val = (input[output_idx] - mean) * inv_std;
        if (bias) val += bias[c_out];
        output[output_idx] = val;
    }
}

torch::Tensor conv_transpose_batchnorm_mean_sub_cuda(
    torch::Tensor input, 
    torch::Tensor weight, 
    torch::Tensor bias,
    torch::Tensor running_mean, 
    torch::Tensor running_var, 
    float eps
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, C_in, D_in, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (C_out, C_in, kernel_d, kernel_h, kernel_w)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D (C_out)");
    TORCH_CHECK(running_mean.dim() == 1, "Running mean must be 1D (C_out)");
    TORCH_CHECK(running_var.dim() == 1, "Running var must be 1D (C_out)");
    TORCH_CHECK(input.dtype() == weight.dtype(), "Input and weight must have same dtype");
    TORCH_CHECK(input.dtype() == bias.dtype(), "Input and bias must have same dtype");
    TORCH_CHECK(input.dtype() == running_mean.dtype(), "Input and running mean must have same dtype");
    TORCH_CHECK(input.dtype() == running_var.dtype(), "Input and running var must have same dtype");

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int D_out = (D_in + 2 * pad_d - kernel_d) / stride_d + 1;
    int H_out = (H_in + 2 * pad_h - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_positions = N * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_positions + block_size - 1) / block_size;

    conv_transpose_batchnorm_mean_sub_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        dilation_d, dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_mean_sub_cuda(
    torch::Tensor input, 
    torch::Tensor weight, 
    torch::Tensor bias,
    torch::Tensor running_mean, 
    torch::Tensor running_var, 
    float eps
);
"""

# Load the CUDA extension
conv_bn_mean_extension = load_inline(
    name='conv_bn_mean_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_mean_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        eps = self.batch_norm.eps
        
        return conv_bn_mean_extension.conv_transpose_batchnorm_mean_sub_cuda(
            x, weight, bias, running_mean, running_var, eps
        )