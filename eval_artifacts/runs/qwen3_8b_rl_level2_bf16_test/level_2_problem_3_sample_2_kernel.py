import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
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

__global__ void conv_transpose_add_kernel(
    const float* input, float* output,
    int input_batch, int input_channels,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    const float* weight, const float* bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x;
    int batch = idx / (output_channels * output_height * output_width);
    int remainder = idx % (output_channels * output_height * output_width);
    int channel = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int output_h = remainder / output_width;
    int output_w = remainder % output_width;

    int input_d_start = batch * input_channels * input_depth * output_h * output_w;
    int input_h_start = batch * input_channels * input_depth * output_h * output_w;
    int input_w_start = batch * input_channels * input_depth * output_h * output_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = output_d - kd - output_padding_d;
        if (input_d < 0 || input_d >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = output_h - kh - output_padding_h;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = output_w - kw - output_padding_w;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_offset = input_d_start + input_d * input_channels * input_height * input_width +
                                   channel * input_height * input_width +
                                   input_h_start + input_h * input_width +
                                   input_w_start + input_w;
                sum += input[input_offset];
            }
        }
    }

    sum += self.sum_weight.item();

    float mean = block_reduce_sum(sum) / (kernel_d * kernel_h * kernel_w);
    float inv_std = rsqrtf(block_reduce_sum(sum * sum) / (kernel_d * kernel_h * kernel_w) - mean * mean + 1e-5);

    float result = (sum - mean) * inv_std * self.weight[channel] + self.bias[channel];
    output[idx] = result;
}

__global__ void gelu_kernel(float* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        input[idx] = gelu;
    }
}

torch::Tensor conv_transpose_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding_d - output_padding_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - output_padding_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - output_padding_w) / stride_w + 1;

    int output_channels = weight.size(0);
    int output_size = input_batch * output_channels * output_depth * output_height * output_width;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    dim3 grid(output_size);
    dim3 block(256);

    conv_transpose_add_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch, input_channels,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w
    );

    return output;
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int size = input.numel();
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), size);
    return input;
}
"""

cpp_src = """
torch::Tensor conv_transpose_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
);

torch::Tensor gelu_cuda(torch::Tensor input);
"""

# Compile and load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_add_cuda', 'gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.norm = nn.LayerNorm(norm_shape)
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = custom_ops.conv_transpose_add_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.kernel_size[0], self.conv_transpose.kernel_size[1], self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0], self.conv_transpose.stride[1], self.conv_transpose.stride[2],
            self.conv_transpose.padding[0], self.conv_transpose.padding[1], self.conv_transpose.padding[2],
            self.conv_transpose.output_padding[0], self.conv_transpose.output_padding[1], self.conv_transpose.output_padding[2]
        )
        x = custom_ops.gelu_cuda(x)
        return x