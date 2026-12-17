import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused softmax, add bias, scale, and sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_softmax_add_scale_sigmoid_kernel(
    const float* input,
    float* output,
    const float* bias,
    float scaling_factor,
    int N, int C, int H, int W,
    int C_stride, int H_stride, int W_stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W;
    if (idx >= total_elements) return;

    int n = idx / (H * W);
    int remaining = idx % (H * W);
    int h = remaining / W;
    int w = remaining % W;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx];
        max_val = fmaxf(max_val, val);
    }

    __shared__ float shared_max[32];
    shared_max[threadIdx.x] = max_val;
    __syncthreads();

    float block_max = -INFINITY;
    for (int s = blockDim.x / 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            block_max = fmaxf(block_max, shared_max[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_max[0] = block_max;
    }
    __syncthreads();

    float sum_val = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx];
        sum_val += expf(val - block_max);
    }

    __shared__ float shared_sum[32];
    shared_sum[threadIdx.x] = sum_val;
    __syncthreads();

    for (int s = blockDim.x / 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_sum[0] /= blockDim.x;
    }
    __syncthreads();

    float softmax = expf((sum_val / blockDim.x) - block_max);
    softmax = (softmax + bias[c]) * scaling_factor;
    output[idx] = 1.0f / (1.0f + expf(-softmax));
}

torch::Tensor fused_softmax_add_scale_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);

    int total_elements = N * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_softmax_add_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        scaling_factor,
        N, C, H, W,
        C * H * W, H * W, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_softmax_add_scale_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_softmax_add_scale_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        return fused_ops.fused_softmax_add_scale_sigmoid_cuda(x, self.bias, self.scaling_factor)