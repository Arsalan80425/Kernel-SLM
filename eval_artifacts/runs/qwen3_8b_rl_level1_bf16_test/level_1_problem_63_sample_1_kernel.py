import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused convolution kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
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
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int H_in,
    int W_in
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int batch_size = output_shape[0];
    int H_out = output_shape[2];
    int W_out = output_shape[3];
    int C_out = output_shape[1];

    if (idx >= batch_size * C_out * H_out * W_out) {
        return;
    }

    int b = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int start_h = h_out * stride - padding;
        int start_w = w_out * stride - padding;

        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int h_in = start_h + i * dilation;
                int w_in = start_w + j * dilation;

                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = b * in_channels * H_in * W_in +
                                    c_in * H_in * W_in +
                                    h_in * W_in +
                                    w_in;
                    float val = input[input_idx];
                    sum += val * weight[c_out * in_channels * kernel_size * kernel_size +
                                        c_in * kernel_size * kernel_size +
                                        i * kernel_size +
                                        j];
                }
            }
        }
    }

    sum = block_reduce_sum(sum);
    output[idx] = sum;
}

torch::Tensor fused_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation
) {
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({input.size(0), out_channels, H_out, W_out}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        H_in,
        W_in
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation);
"""

# Load the CUDA extension
fused_conv2d = load_inline(
    name='fused_conv2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv2d.fused_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )