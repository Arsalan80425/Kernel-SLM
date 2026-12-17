import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused depthwise and pointwise convolutions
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    const float* pointwise_bias,
    float* output,
    int input_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int H_out,
    int W_out,
    int C_out,
    int B,
    int H_in,
    int W_in,
    int N,
    int C_in,
    int stride_n,
    int stride_c_in,
    int stride_h_in,
    int stride_w_in,
    int stride_c_out,
    int stride_h_out,
    int stride_w_out
) {
    extern __shared__ float sdata[];

    int idx = blockIdx.x;
    int n = idx / (H_out * W_out);
    int remainder = idx % (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_out = blockIdx.y;
    int total_elements = N * H_out * W_out * C_out;
    int linear_idx = idx * C_out + c_out;

    int c_in = c_out * input_channels / C_out;

    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;

    for (int dh = 0; dh < kernel_size; dh++) {
        for (int dw = 0; dw < kernel_size; dw++) {
            int h_in = h_start + dh * dilation;
            int w_in = w_start + dw * dilation;

            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in_idx = threadIdx.x;
                int input_offset = n * stride_n + c_in * stride_c_in + h_in * stride_h_in + w_in * stride_w_in;
                float val = input[input_offset];

                sum += val * depthwise_weights[c_in_idx];
            }
        }
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        int output_offset = n * stride_n + c_out * stride_c_out + h_out * stride_h_out + w_out * stride_w_out;
        output[output_offset] = sum * pointwise_weights[c_out] + pointwise_bias[c_out];
    }
}

torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = pointwise_weights.size(0);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_blocks = N * H_out * W_out;
    int blocks_per_grid = (total_blocks + 31) / 32;

    fused_depthwise_pointwise_kernel<<<blocks_per_grid, 32, 32 * sizeof(float)>>>(
        input.const_data_ptr<float>(),
        depthwise_weights.const_data_ptr<float>(),
        pointwise_weights.const_data_ptr<float>(),
        pointwise_bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C_in,
        kernel_size,
        stride,
        padding,
        dilation,
        H_out,
        W_out,
        C_out,
        N,
        H_in,
        W_in,
        C_in,
        H_in,
        W_in,
        C_out,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_pointwise_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.pointwise.bias if self.pointwise.bias is not None else torch.tensor([]),
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0],
            self.depthwise.dilation[0]
        )