```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for fused ConvTranspose3d + BatchNorm3d + MeanSubtraction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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

__global__ void fused_conv_bn_sub_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    const float* running_mean, const float* running_var,
    const float* gamma, const float* beta,
    int N, int C, int D_in, int H_in, int W_in,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int D_out, int H_out, int W_out,
    int input_stride_n, int input_stride_c, int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_d, int output_stride_h, int output_stride_w,
    int weight_stride_c, int weight_stride_d, int weight_stride_h, int weight_stride_w,
    int bias_stride_c,
    int running_mean_stride_c, int running_var_stride_c,
    int gamma_stride_c, int beta_stride_c
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * C * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate 5D output indices
    const int n = idx / (C * D_out * H_out * W_out);
    const int rem = idx % (C * D_out * H_out * W_out);
    const int c = rem / (D_out * H_out * W_out);
    const int spatial_idx = rem % (D_out * H_out * W_out);
    const int d_out = spatial_idx / (H_out * W_out);
    const int rem_spatial = spatial_idx % (H_out * W_out);
    const int h_out = rem_spatial / W_out;
    const int w_out = rem_spatial % W_out;

    // Calculate input window start indices
    const int d_in_start = d_out * stride_d - padding_d;
    const int h_in_start = h_out * stride_h - padding_h;
    const int w_in_start = w_out * stride_w - padding_w;

    // ConvTranspose3d computation
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        const int d_in = d_in_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            const int h_in = h_in_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                const int w_in = w_in_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                const int input_offset = n * input_stride_n + c * input_stride_c + d_in * input_stride_d + h_in * input_stride_h + w_in * input_stride_w;
                const float val = input[input_offset];
                sum += val * weight[c * weight_stride_c + kd * weight_stride_d + kh * weight_stride_h + kw * weight_stride_w];
            }
        }
    }

    // Apply bias
    sum += bias[c * bias_stride_c];

    // BatchNorm3d computation
    const float mean = running_mean[c * running_mean_stride_c];
    const float var = running_var[c * running_var_stride_c];
    const float inv_std = rsqrtf(var + 1e-5f);
    const float gamma_val = gamma[c * gamma_stride_c];
    const float beta_val = beta[c * beta_stride_c];
    sum = (sum - mean) * inv_std * gamma_val + beta_val;

    // Store to output
    const int output_offset = n * output_stride_n + c * output_stride_c + d_out * output_stride_d + h_out * output_stride_h + w_out * output_stride_w;
    output[output_offset] = sum;
}

torch::Tensor fused_conv_bn_sub_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D_in = input.size(2);
    const int H_in = input.size(3);
    const int W_in = input.size(4);

    const int D_out = (D_in + 2 * padding_d - kernel_d) / stride_d + 1;
    const int H_out = (H_in + 2 * padding_h - kernel_h) / stride_h + 1;
    const int W_out = (W_in + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    const int input_stride_n = input.stride(0);
    const int input_stride_c = input.stride(1);
    const int input_stride_d = input.stride(2);
    const int input_stride_h = input.stride(3);
    const int input_stride_w = input.stride(4);

    const int output_stride_n = output.stride(0);
    const int output_stride_c = output.stride(1);
    const int output_stride_d = output.stride(2);
    const int output_stride_h = output.stride(3);
    const int output_stride_w = output.stride(4);

    const int weight_stride_c = weight.stride(0);
    const int weight_stride_d = weight.stride(1);
    const int weight_stride_h = weight.stride(2);
    const int weight_stride_w = weight.stride(3);

    const int bias_stride_c = bias.stride(0);
    const int running_mean_stride_c = running_mean.stride(0);
    const int running_var_stride_c = running_var.stride(0);
    const int gamma_stride_c = gamma.stride(0);
    const int beta_stride_c = beta.stride(0);

    const int total_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_bn_sub_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        D_out, H_out, W_out,
        input_stride_n, input_stride_c, input_stride_d, input_stride_h, input_stride_w,
        output_stride_n, output_stride_c, output_stride_d, output_stride_h, output_stride_w,
        weight_stride_c, weight_stride_d, weight_stride_h, weight_stride_w,
        bias_stride_c,
        running_mean_stride_c, running_var_stride_c,
        gamma_stride_c, beta_stride_c
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_bn_sub_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_bn_sub_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels