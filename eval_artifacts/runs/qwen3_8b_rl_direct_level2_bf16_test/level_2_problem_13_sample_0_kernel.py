import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, Mean Pooling, Bias Add, Softmax, Tanh, and Scaling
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

__global__ void fused_ops_kernel(
    const float* input,
    const float* bias,
    float scaling_factor,
    float* output,
    int B, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_d, int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * output_d * output_h * output_w) return;

    // Calculate output indices
    int b = idx / (C * output_d * output_h * output_w);
    int remainder = idx % (C * output_d * output_h * output_w);
    int c = remainder / (output_d * output_h * output_w);
    remainder %= (output_d * output_h * output_w);
    int od = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    // Calculate input window
    int start_d = od * stride_d - padding_d;
    int end_d = start_d + kernel_d;
    int start_h = oh * stride_h - padding_h;
    int end_h = start_h + kernel_h;
    int start_w = ow * stride_w - padding_w;
    int end_w = start_w + kernel_w;

    // Compute sum over input window
    float sum = 0.0f;
    for (int id = start_d; id < end_d; ++id) {
        for (int ih = start_h; ih < end_h; ++ih) {
            for (int iw = start_w; iw < end_w; ++iw) {
                int input_idx = b * C * D * H * W + c * D * H * W + id * H * W + ih * W + iw;
                sum += input_idx < (B * C * D * H * W) ? input[input_idx] : 0.0f;
            }
        }
    }

    // Warp-level reduction
    float warp_sum = warp_reduce_sum(sum);

    // Apply bias and scaling
    float val = warp_sum + bias[c] * scaling_factor;

    // Compute softmax
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < output_d; i += blockDim.x) {
        int input_idx = b * C * D * H * W + c * D * H * W + i * H * W + oh * W + ow;
        max_val = fmaxf(max_val, input_idx < (B * C * D * H * W) ? input[input_idx] : -INFINITY);
    }
    max_val = warp_reduce_sum(max_val);

    float sum_softmax = 0.0f;
    for (int i = threadIdx.x; i < output_d; i += blockDim.x) {
        int input_idx = b * C * D * H * W + c * D * H * W + i * H * W + oh * W + ow;
        sum_softmax += input_idx < (B * C * D * H * W) ? expf(input[input_idx] - max_val) : 0.0f;
    }
    sum_softmax = warp_reduce_sum(sum_softmax);

    float softmax_val = sum_softmax > 0 ? expf(val - max_val) / sum_softmax : 0.0f;

    // Apply tanh
    output[idx] = tanhf(softmax_val);
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_d = (D - 1) * stride_d + kernel_d - 2 * padding_d;
    int output_h = (H - 1) * stride_h + kernel_h - 2 * padding_h;
    int output_w = (W - 1) * stride_w + kernel_w - 2 * padding_w;

    auto output = torch::empty({B, C, output_d, output_h, output_w}, input.options());

    int num_elements = B * C * output_d * output_h * output_w;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        B, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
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
        kernel_d, kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose.stride
        padding_d, padding_h, padding_w = self.conv_transpose.padding
        return fused_ops.fused_ops_cuda(
            x,
            self.bias,
            self.scaling_factor,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w
        )