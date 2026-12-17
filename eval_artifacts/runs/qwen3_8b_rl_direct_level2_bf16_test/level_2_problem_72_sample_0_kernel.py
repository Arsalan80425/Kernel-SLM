```python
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
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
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
    int idx = blockIdx.x;
    int batch = idx / (output_depth * output_height * output_width);
    int remainder = idx % (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    int input_d_start = d * stride_d - padding_d;
    int input_h_start = h * stride_h - padding_h;
    int input_w_start = w * stride_w - padding_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = input_d_start + kd * dilation_d;
        if (input_d < 0 || input_d >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = input_h_start + kh * dilation_h;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = input_w_start + kw * dilation_w;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                input_channels * input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;

                sum += input[input_idx];
            }
        }
    }

    int output_idx = batch * output_channels * output_depth * output_height * output_width +
                     output_channels * d * output_height * output_width +
                     h * output_width +
                     w;

    output[output_idx] = sum;
}

__global__ void batch_norm3d_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    float* running_mean, float* running_var,
    float eps
) {
    int idx = blockIdx.x;
    int batch = idx / (output_depth * output_height * output_width);
    int remainder = idx % (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    int input_idx = batch * output_channels * output_depth * output_height * output_width +
                    output_channels * d * output_height * output_width +
                    h * output_width +
                    w;

    float x = input[input_idx];
    float mean = running_mean[batch];
    float var = running_var[batch];
    float inv_std = 1.0f / sqrtf(var + eps);

    float normalized = (x - mean) * inv_std;
    float out = normalized * gamma[0] + beta[0];

    output[input_idx] = out;
}

__global__ void avg_pool3d_kernel(
    const float* input, float* output,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width
) {
    int idx = blockIdx.x;
    int batch = idx / (output_depth * output_height * output_width);
    int remainder = idx % (output_depth * output_height * output_width);
    int d = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h = remainder / output_width;
    int w = remainder % output_width;

    float sum = 0.0f;

    for (int kd = 0; kd < 2; ++kd) {
        int input_d = d * 2 + kd;
        if (input_d >= input_depth) break;

        for (int kh = 0; kh < 2; ++kh) {
            int input_h = h * 2 + kh;
            if (input_h >= input_height) break;

            for (int kw = 0; kw < 2; ++kw) {
                int input_w = w * 2 + kw;
                if (input_w >= input_width) break;

                int input_idx = batch * output_channels * input_depth * input_height * input_width +
                                output_channels * input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;

                sum += input[input_idx];
            }
        }
    }

    int output_idx = batch * output_channels * output_depth * output_height * output_width +
                     output_channels * d * output_height * output_width +
                     h * output_width +
                     w;

    output[output_idx] = sum / 8.0f;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int output_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int total_blocks = input_batch * output_depth * output_height * output_width;
    conv_transpose3d_kernel<<<total_blocks, 1>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch, input_channels,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w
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
    int batch_size = input.size(0);
    int channels = input.size(1);
    int depth = input.size(2);
    int height = input.size(3);
    int width = input.size(4);

    auto output = torch::empty_like(input);

    int total_blocks = batch_size * depth * height * width;
    batch_norm3d_kernel<<<total_blocks, 1>>>(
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
    int kernel_size,
    int stride
) {
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 - kernel_size) / stride + 1;
    int output_height = (input_height + 2 - kernel_size) / stride + 1;
    int output_width = (input_width + 2 - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), input.size(1), output_depth, output_height, output_width}, input.options());

    int total_blocks = input.size(0) * input.size(1) * output_depth * output_height * output_width;
    avg_pool3d_kernel<<<total_blocks, 1>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_depth, input_height, input_width,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int output_channels, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w, int dilation_d, int dilation_h, int dilation_w);
torch::Tensor batch_norm3d_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor running_mean, torch::Tensor running_var, float eps);
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride);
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
        x = custom_ops.conv_transpose3d_cuda(
            x,
            self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.stride[2],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv