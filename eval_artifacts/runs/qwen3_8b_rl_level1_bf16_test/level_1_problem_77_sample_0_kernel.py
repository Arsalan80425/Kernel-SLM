import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D Transposed Convolution
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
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
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width
) {
    const int n = blockIdx.x / (output_height * output_width);
    const int remainder = blockIdx.x % (output_height * output_width);
    const int h_out = remainder / output_width;
    const int w_out = remainder % output_width;

    const int c_out = blockIdx.y;
    const int d_out = blockIdx.z;

    const int input_d_start = d_out * stride - padding;
    const int input_h_start = h_out * stride - padding;
    const int input_w_start = w_out * stride - padding;

    const float* weight_ptr = weight + c_out * in_channels * kernel_size * kernel_size * kernel_size;
    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        const float* input_ptr = input + n * in_channels * input_depth * input_height * input_width + c_in * input_depth * input_height * input_width;
        const float* weight_c_ptr = weight_ptr + c_in * kernel_size * kernel_size * kernel_size;

        for (int kd = 0; kd < kernel_size; ++kd) {
            const int input_d = input_d_start + kd * dilation;
            if (input_d < 0 || input_d >= input_depth) continue;
            const float* input_kd_ptr = input_ptr + input_d * input_height * input_width;

            for (int kh = 0; kh < kernel_size; ++kh) {
                const int input_h = input_h_start + kh * dilation;
                if (input_h < 0 || input_h >= input_height) continue;
                const float* input_kh_ptr = input_kd_ptr + input_h * input_width;

                for (int kw = 0; kw < kernel_size; ++kw) {
                    const int input_w = input_w_start + kw * dilation;
                    if (input_w < 0 || input_w >= input_width) continue;
                    const float input_val = input_kh_ptr[input_w];

                    const float weight_val = *weight_c_ptr++;
                    sum += input_val * weight_val;
                }
            }
        }
    }

    sum = block_reduce_sum(sum);

    const float bias_val = bias ? bias[c_out] : 0.0f;
    const float output_val = sum + bias_val;
    output[d_out * batch_size * output_height * output_width + n * output_height * output_width + h_out * output_width + w_out] = output_val;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    const int batch_size = input.size(0);
    const int in_channels = input.size(1);
    const int input_depth = input.size(2);
    const int input_height = input.size(3);
    const int input_width = input.size(4);

    const int out_channels = weight.size(0);
    const int kernel_size_3d = kernel_size * kernel_size * kernel_size;

    const int output_depth = (input_depth + 2 * padding - dilation) / stride + 1;
    const int output_height = (input_height + 2 * padding - dilation) / stride + 1;
    const int output_width = (input_width + 2 * padding - dilation) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    const dim3 block(256, 1, 1);
    const dim3 grid(batch_size, output_height, output_width);

    conv_transpose3d_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([], dtype=x.dtype, device=x.device),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.dilation[0]
        )