import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for ConvTranspose + Mul + AvgPool
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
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

__global__ void fused_conv_transpose_mul_avgpool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float multiplier,
    float* output,
    int batch_size,
    int in_channels,
    int input_height,
    int input_width,
    int out_channels,
    int output_height,
    int output_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int weight_h,
    int weight_w
) {
    int n = blockIdx.x;
    if (n >= batch_size) return;

    const float* input_n = input + n * in_channels * input_height * input_width;
    const float* weight_n = weight + n * in_channels * weight_h * weight_w;
    const float* bias_n = bias + n * out_channels;

    int c_out = blockIdx.y;
    if (c_out >= out_channels) return;

    int idx = blockIdx.z;
    if (idx >= output_height * output_width) return;

    int h_out = idx / output_width;
    int w_out = idx % output_width;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int h = start_h; h < start_h + kernel_h; ++h) {
            for (int w = start_w; w < start_w + kernel_w; ++w) {
                if (h >= 0 && h < input_height && w >= 0 && w < input_width) {
                    int input_idx = c_in * input_height * input_width + h * input_width + w;
                    sum += input_n[input_idx] * weight_n[c_in * weight_h * weight_w + h - start_h + padding_h * kernel_h * kernel_w + w - start_w + padding_w];
                }
            }
        }
    }

    sum += bias_n[c_out];
    sum *= multiplier;

    float total_elements = kernel_h * kernel_w;
    float avg = block_reduce_sum(sum) / total_elements;

    int output_idx = n * out_channels * output_height * output_width + c_out * output_height * output_width + idx;
    output[output_idx] = avg;
}

torch::Tensor fused_conv_transpose_mul_avgpool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float multiplier,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int out_channels = weight.size(0);
    int output_height = (input_height + 2 * padding_h - kernel_h + output_padding_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w + output_padding_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, 1, 1}, input.options());
    int total_blocks = batch_size * out_channels * output_height * output_width;

    dim3 grid(total_blocks);
    dim3 block(256);

    fused_conv_transpose_mul_avgpool_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        multiplier,
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        input_height,
        input_width,
        out_channels,
        output_height,
        output_width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        kernel_h,
        kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_mul_avgpool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float multiplier,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_mul_avgpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        return fused_ops.fused_conv_transpose_mul_avgpool_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.multiplier,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1]
        )