import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused softmax, subtract, swish, and max operations
source = """
#include <torch/extension.h>

__global__ void fused_softmax_subtract_swish_max_kernel(
    const float* input,
    const float* subtract,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    int kernel_size,
    int stride,
    int pool_kernel_size,
    int pool_stride,
    int pool_padding
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * D * H * W) return;

    int n = index / (D * H * W);
    int remaining = index % (D * H * W);
    int d = remaining / (H * W);
    int remaining_hw = remaining % (H * W);
    int h = remaining_hw / W;
    int w = remaining_hw % W;

    float max_val = -INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        sum += expf(input[input_idx] - max_val);
    }

    float inv_sum = 1.0f / sum;
    float max_output = -INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
        float val = expf(input[input_idx] - max_val) * inv_sum;
        val -= subtract[c];
        val = val * __nv_sigmoidf(val);
        max_output = fmaxf(max_output, val);
    }

    int output_idx = n * D * H * W + d * H * W + h * W + w;
    output[output_idx] = max_output;
}

torch::Tensor fused_softmax_subtract_swish_max_cuda(
    torch::Tensor input,
    torch::Tensor subtract,
    int kernel_size,
    int stride,
    int pool_kernel_size,
    int pool_stride,
    int pool_padding
) {
    auto input_contig = input.contiguous();
    auto subtract_contig = subtract.contiguous();
    auto output = torch::empty({input_contig.size(0), D, H, W}, input_contig.options());

    int N = input_contig.size(0);
    int C = input_contig.size(1);
    int D = input_contig.size(2);
    int H = input_contig.size(3);
    int W = input_contig.size(4);

    int total_positions = N * D * H * W;
    int block_size = 256;
    int grid_size = (total_positions + block_size - 1) / block_size;

    fused_softmax_subtract_swish_max_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        subtract_contig.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride,
        pool_kernel_size, pool_stride, pool_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_subtract_swish_max_cuda(
    torch::Tensor input,
    torch::Tensor subtract,
    int kernel_size,
    int stride,
    int pool_kernel_size,
    int pool_stride,
    int pool_padding
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_subtract_swish_max_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))  # Maintain parameter name and shape

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        x = fused_ops.fused_softmax_subtract_swish_max_cuda(
            x,
            self.subtract,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.max_pool.kernel_size[0],
            self.max_pool.stride[0],
            self.max_pool.padding[0]
        )
        return x