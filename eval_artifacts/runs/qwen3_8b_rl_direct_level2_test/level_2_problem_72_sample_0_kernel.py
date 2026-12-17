import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for ConvTranspose3d, BatchNorm3d, and AvgPool3d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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

__global__ void conv_transpose3d_kernel(
    const float* input, float* output,
    int input_batch, int input_channels,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = input_batch * input_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    int b = idx / (input_channels * output_depth * output_height * output_width);
    int rem = idx % (input_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_in_start + kd * dilation_d;
        if (d_in < 0 || d_in >= input_depth) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_in_start + kh * dilation_h;
            if (h_in < 0 || h_in >= input_height) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_in_start + kw * dilation_w;
                if (w_in < 0 || w_in >= input_width) continue;
                int input_idx = b * input_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    output[idx] = sum / (kernel_d * kernel_h * kernel_w);
}

__global__ void batch_norm3d_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    const float* running_mean, const float* running_var,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = input->numel();
    if (idx >= total_elements) return;

    float x = input[idx];
    float mean = running_mean[idx % running_mean->numel()];
    float var = running_var[idx % running_var->numel()];
    int c = (idx / running_var->numel()) % gamma->numel();
    float gamma_val = gamma[c];
    float beta_val = beta[c];

    float inv_std = rsqrtf(var + eps);
    output[idx] = (x - mean) * inv_std * gamma_val + beta_val;
}

__global__ void avg_pool3d_kernel(
    const float* input, float* output,
    int input_batch, int input_channels,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = input_batch * input_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    int b = idx / (input_channels * output_depth * output_height * output_width);
    int rem = idx % (input_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    int d_start = d_out * 2;
    int h_start = h_out * 2;
    int w_start = w_out * 2;

    float sum = 0.0f;
    for (int kd = 0; kd < 2; ++kd) {
        int d_in = d_start + kd;
        if (d_in >= input_depth) continue;
        for (int kh = 0; kh < 2; ++kh) {
            int h_in = h_start + kh;
            if (h_in >= input_height) continue;
            for (int kw = 0; kw < 2; ++kw) {
                int w_in = w_start + kw;
                if (w_in >= input_width) continue;
                int input_idx = b * input_channels * input_depth * input_height * input_width +
                                c * input_depth * input_height * input_width +
                                d_in * input_height * input_width +
                                h_in * input_width +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    output[idx] = sum / 4.0f;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - dilation) / stride + 1;
    int output_height = (input_height + 2 * padding - dilation) / stride + 1;
    int output_width = (input_width + 2 * padding - dilation) / stride + 1;

    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch, input_channels,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        dilation, dilation, dilation
    );

    return output;
}

torch::Tensor batch_norm3d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    auto output = torch::empty_like(input);

    int total_elements = input.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    batch_norm3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps
    );

    return output;
}

torch::Tensor avg_pool3d_cuda(
    torch::Tensor input,
    int kernel_size
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = input_depth / 2;
    int output_height = input_height / 2;
    int output_width = input_width / 2;

    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch, input_channels,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
torch::Tensor batch_norm3d_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda', 'batch_norm3d_cuda', 'avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm3d(out_channels)
        self.avg_pool1 = nn.AvgPool3d(kernel_size=2)
        self.avg_pool2 = nn.AvgPool3d(kernel_size=2)

    def forward(self, x):
        x = custom_ops.conv_transpose3d_cuda(x, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0], self.conv_transpose.dilation[0])
        x = custom_ops.batch_norm3d_cuda(x, self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.running_mean, self.batch_norm.running_var, self.batch_norm.eps)
        x = custom_ops.avg_pool3d_cuda(x, 2)
        x = custom_ops.avg_pool3d_cuda(x, 2)
        return x