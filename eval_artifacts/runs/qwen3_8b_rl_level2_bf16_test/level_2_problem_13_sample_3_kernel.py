import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int B, int C, int D, int H, int W,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int input_d, int input_h, int input_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = B * C_out * D_out * H_out * W_out;
    if (idx >= total_output_elements) return;

    int b = idx / (C_out * D_out * H_out * W_out);
    int rem = idx % (C_out * D_out * H_out * W_out);
    int c_out = rem / (D_out * H_out * W_out);
    rem %= (D_out * H_out * W_out);
    int d_out = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int input_d_start = d_out * stride_d - padding_d;
    int input_h_start = h_out * stride_h - padding_h;
    int input_w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_d_end = input_d_start + kd;
                int input_h_end = input_h_start + kh;
                int input_w_end = input_w_start + kw;

                if (input_d_end < 0 || input_d_end >= input_d ||
                    input_h_end < 0 || input_h_end >= input_h ||
                    input_w_end < 0 || input_w_end >= input_w) {
                    continue;
                }

                int input_idx = b * C * input_d * input_h * input_w +
                                c_out * input_d * input_h * input_w +
                                input_d_end * input_h * input_w +
                                input_h_end * input_w +
                                input_w_end;

                sum += input[input_idx];
            }
        }
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        int output_idx = b * C_out * D_out * H_out * W_out +
                         c_out * D_out * H_out * W_out +
                         d_out * H_out * W_out +
                         h_out * W_out +
                         w_out;

        float val = sum / kernel_d / kernel_h / kernel_w;
        val += bias[c_out];
        val = (val > 0) ? val : 0;
        val = (val < 1) ? val : 1;
        val = (val > 0.5f) ? 1.0f : 0.0f;
        val *= scaling_factor;
        output[output_idx] = val;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int C_out = weight.size(0);
    int kernel_size = weight.size(2);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int total_output_elements = B * C_out * D * H * W;
    int block_size = 256;
    int grid_size = (total_output_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        B, C, D, H, W,
        C_out, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        input_d, input_h, input_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        kernel_d = self.conv_transpose.kernel_size[0]
        kernel_h = self.conv_transpose.kernel_size[1]
        kernel_w = self.conv_transpose.kernel_size[2]
        stride_d = self.conv_transpose.stride[0]
        stride_h = self.conv_transpose.stride[1]
        stride_w = self.conv_transpose.stride[2]
        padding_d = self.conv_transpose.padding[0]
        padding_h = self.conv_transpose.padding[1]
        padding_w = self.conv_transpose.padding[2]

        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.scaling_factor,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w
        )