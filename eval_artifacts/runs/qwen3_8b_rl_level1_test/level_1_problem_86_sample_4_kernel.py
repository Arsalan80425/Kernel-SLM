import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused depthwise + pointwise convolution
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_depthwise_pointwise_conv_kernel(
    const float* input, const float* depthwise_weight, const float* pointwise_weight,
    const float* depthwise_bias, const float* pointwise_bias,
    float* output, int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_h, int output_stride_w,
    int kernel_size, int stride, int padding, int dilation, int in_channels, int out_channels,
    int height_out, int width_out, int batch_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * height_out * width_out;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (out_channels * height_out * width_out);
    int remaining = idx % (out_channels * height_out * width_out);
    int c_out = remaining / (height_out * width_out);
    remaining %= (height_out * width_out);
    int h_out = remaining / width_out;
    int w_out = remaining % width_out;

    // Calculate input window for depthwise convolution
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;

    // Compute depthwise convolution sum
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int h_in = h_start + kh * dilation;
            int w_in = w_start + kw * dilation;

            if (h_in >= 0 && h_in < input_stride_h && w_in >= 0 && w_in < input_stride_w) {
                int c_in = threadIdx.x;
                int input_idx = n * input_stride_n + c_in * input_stride_c + h_in * input_stride_h + w_in * input_stride_w;
                float val = input[input_idx];

                // Apply depthwise weight and bias
                val *= depthwise_weight[c_in * in_channels + c_in];
                val += depthwise_bias[c_in];

                sum += val;
            }
        }
    }

    // Warp-level reduction
    sum = warp_reduce_sum(sum);

    __shared__ float shm[32];
    if (threadIdx.x % WARP_SIZE == 0) {
        int warp_id = threadIdx.x / WARP_SIZE;
        shm[warp_id] = sum;
    }
    __syncthreads();

    sum = (threadIdx.x < blockDim.x / WARP_SIZE) ? shm[threadIdx.x] : 0.0f;
    sum = warp_reduce_sum(sum);

    // Apply pointwise weights and bias
    if (threadIdx.x == 0) {
        int c_out_idx = c_out * out_channels + c_out;
        float pointwise_weight_val = pointwise_weight[c_out_idx];
        float pointwise_bias_val = pointwise_bias[c_out_idx];
        output[idx] = sum * pointwise_weight_val + pointwise_bias_val;
    }
}

torch::Tensor fused_depthwise_pointwise_conv_cuda(
    torch::Tensor input, torch::Tensor depthwise_weight, torch::Tensor pointwise_weight,
    torch::Tensor depthwise_bias, torch::Tensor pointwise_bias,
    int kernel_size, int stride, int padding, int dilation) {

    int in_channels = input.size(1);
    int batch_size = input.size(0);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int height_out = (height_in + 2 * padding - dilation * (kernel_size - 1) - stride) / stride + 1;
    int width_out = (width_in + 2 * padding - dilation * (kernel_size - 1) - stride) / stride + 1;

    auto output = torch::empty({batch_size, pointwise_weight.size(0), height_out, width_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        depthwise_weight.const_data_ptr<float>(),
        pointwise_weight.const_data_ptr<float>(),
        depthwise_bias.const_data_ptr<float>(),
        pointwise_bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        kernel_size, stride, padding, dilation, in_channels, pointwise_weight.size(0),
        height_out, width_out, batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_conv_cuda(
    torch::Tensor input, torch::Tensor depthwise_weight, torch::Tensor pointwise_weight,
    torch::Tensor depthwise_bias, torch::Tensor pointwise_bias,
    int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_pointwise_conv_cuda(
            x, self.depthwise.weight, self.pointwise.weight,
            self.depthwise.bias, self.pointwise.bias,
            self.depthwise.kernel_size[0], self.depthwise.stride[0],
            self.depthwise.padding[0], self.depthwise.dilation[0]
        )