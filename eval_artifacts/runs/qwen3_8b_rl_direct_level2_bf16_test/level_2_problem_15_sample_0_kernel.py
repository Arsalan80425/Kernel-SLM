import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + BatchNorm3d + MeanSubtraction
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose_batchnorm_mean_subtraction_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    float eps
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int c_in = blockIdx.y;
    if (c_in >= C_in) return;

    int c_out = blockIdx.z;
    if (c_out >= C_out) return;

    int d_out = threadIdx.x;
    int h_out = threadIdx.y;
    int w_out = threadIdx.z;

    if (d_out >= D_out || h_out >= H_out || w_out >= W_out) return;

    // Calculate input spatial dimensions
    int d_in_start = d_out * stride_d - padding;
    int h_in_start = h_out * stride_h - padding;
    int w_in_start = w_out * stride_w - padding;

    // Calculate input window bounds
    int d_in_end = d_in_start + kernel_d;
    int h_in_end = h_in_start + kernel_h;
    int w_in_end = w_in_start + kernel_w;

    // Clamp to valid input range
    d_in_start = max(d_in_start, 0);
    h_in_start = max(h_in_start, 0);
    w_in_start = max(w_in_start, 0);
    d_in_end = min(d_in_end, D_in);
    h_in_end = min(h_in_end, H_in);
    w_in_end = min(w_in_end, W_in);

    // Calculate number of valid input elements
    int valid_d = d_in_end - d_in_start;
    int valid_h = h_in_end - h_in_start;
    int valid_w = w_in_end - w_in_start;

    // Initialize sum and sum_sq
    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute sum and sum_sq using warp reduction
    for (int d = d_in_start; d < d_in_end; ++d) {
        for (int h = h_in_start; h < h_in_end; ++h) {
            for (int w = w_in_start; w < w_in_end; ++w) {
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    // Warp reduction
    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    // Block reduction for sum and sum_sq
    __shared__ float s_sum[32];
    __shared__ float s_sum_sq[32];

    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    if (lane == 0) {
        s_sum[wid] = sum;
        s_sum_sq[wid] = sum_sq;
    }
    __syncthreads();

    if (wid == 0) {
        sum = (lane < blockDim.x / WARP_SIZE) ? s_sum[lane] : 0.0f;
        sum_sq = (lane < blockDim.x / WARP_SIZE) ? s_sum_sq[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        sum_sq = warp_reduce_sum(sum_sq);
    }

    if (lane == 0) {
        s_sum[0] = sum;
        s_sum_sq[0] = sum_sq;
    }
    __syncthreads();

    float total_sum = s_sum[0];
    float total_sum_sq = s_sum_sq[0];

    float mean = total_sum / valid_d / valid_h / valid_w;
    float var = (total_sum_sq / valid_d / valid_h / valid_w) - (mean * mean);

    // Compute output elements
    for (int d = d_in_start; d < d_in_end; ++d) {
        for (int h = h_in_start; h < h_in_end; ++h) {
            for (int w = w_in_start; w < w_in_end; ++w) {
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d * H_in * W_in +
                                h * W_in +
                                w;
                float val = input[input_idx];

                // Compute output index
                int output_idx = n * C_out * D_out * H_out * W_out +
                                 c_out * D_out * H_out * W_out +
                                 d_out * H_out * W_out +
                                 h_out * W_out +
                                 w_out;

                // Apply ConvTranspose3d weights and bias
                float weight_val = weight[c_out * C_in * kernel_d * kernel_h * kernel_w +
                                         c_in * kernel_d * kernel_h * kernel_w +
                                         (d - d_in_start) * kernel_h * kernel_w +
                                         (h - h_in_start) * kernel_w +
                                         (w - w_in_start)];

                float transformed_val = val * weight_val;

                if (bias) {
                    transformed_val += bias[c_out];
                }

                // Apply BatchNorm3d
                float inv_std = rsqrtf(var + eps);
                transformed_val = (transformed_val - mean) * inv_std;

                // Apply mean subtraction
                transformed_val -= mean;

                output[output_idx] = transformed_val;
            }
        }
    }
}

torch::Tensor conv_transpose_batchnorm_mean_subtraction_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int D_out = (D_in - 1) * stride_d + kernel_d - 2 * padding;
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    dim3 grid(N, C_in, C_out);
    dim3 block(32, 1, 1);

    conv_transpose_batchnorm_mean_subtraction_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_out,
        H_out,
        W_out,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_mean_subtraction_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_mean_subtraction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.batch_norm = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        return conv_ext.conv_transpose_batchnorm_mean_subtraction_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.empty(0),
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.eps
        )