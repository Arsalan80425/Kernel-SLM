import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for ConvTranspose3d and fused pooling/activation operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDAMathCompat.h>
#include <cublasLt.h>

__global__ void fused_pool_add_softmax_tanh_scale_kernel(
    const float* input,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    float scaling_factor,
    int64_t input_stride_n,
    int64_t input_stride_c,
    int64_t input_stride_d,
    int64_t input_stride_h,
    int64_t input_stride_w,
    int64_t output_stride_n,
    int64_t output_stride_c,
    int64_t output_stride_h,
    int64_t output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int rem = idx % (C * H * W);
    int c = rem / (H * W);
    rem %= H * W;
    int h = rem / W;
    int w = rem % W;

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        int input_idx = n * input_stride_n + c * input_stride_c + d * input_stride_d + h * input_stride_h + w * input_stride_w;
        sum += input[input_idx];
    }
    float mean = sum / D;

    float max_val = -INFINITY;
    for (int d = 0; d < D; ++d) {
        int input_idx = n * input_stride_n + c * input_stride_c + d * input_stride_d + h * input_stride_h + w * input_stride_w;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum_exp = 0.0f;
    for (int d = 0; d < D; ++d) {
        int input_idx = n * input_stride_n + c * input_stride_c + d * input_stride_d + h * input_stride_h + w * input_stride_w;
        sum_exp += expf(input[input_idx] - max_val);
    }
    float softmax = sum_exp > 1e-10 ? (expf((input[output_idx] - max_val) / sum_exp)) : 0.0f;

    output[output_idx] = softmax * scaling_factor;
}

torch::Tensor fused_pool_add_softmax_tanh_scale_cuda(
    torch::Tensor input,
    float scaling_factor
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C, 1, H, W}, input.options());

    int total_elements = N * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    int64_t input_stride_n = input.stride(0);
    int64_t input_stride_c = input.stride(1);
    int64_t input_stride_d = input.stride(2);
    int64_t input_stride_h = input.stride(3);
    int64_t input_stride_w = input.stride(4);

    int64_t output_stride_n = output.stride(0);
    int64_t output_stride_c = output.stride(1);
    int64_t output_stride_h = output.stride(3);
    int64_t output_stride_w = output.stride(4);

    fused_pool_add_softmax_tanh_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        scaling_factor,
        input_stride_n, input_stride_c, input_stride_d, input_stride_h, input_stride_w,
        output_stride_n, output_stride_c, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_pool_add_softmax_tanh_scale_cuda(torch::Tensor input, float scaling_factor);
"""

# Load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_pool_add_softmax_tanh_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = custom_ops.fused_pool_add_softmax_tanh_scale_cuda(x, self.scaling_factor)
        return x