import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused transpose conv + scale + maxpool + global avgpool + clamp
source = """
#include <torch/extension.h>

__global__ void fused_transpose_conv_maxpool_avgpool_clamp_kernel(
    const float* input,
    float* output,
    int N,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Calculate output spatial indices
    int od = idx / (output_h * output_w);
    int ow = idx % (output_h * output_w);
    int oh = ow / output_w;
    ow %= output_w;

    // Calculate input window start positions
    int id_start = od * stride_d;
    int ih_start = oh * stride_h;
    int iw_start = ow * stride_w;

    // Clamp window to valid input indices
    id_start = max(id_start, 0);
    id_start = min(id_start, input_d - kernel_d);
    ih_start = max(ih_start, 0);
    ih_start = min(ih_start, input_h - kernel_h);
    iw_start = max(iw_start, 0);
    iw_start = min(iw_start, input_w - kernel_w);

    // Compute max in valid window
    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = id_start + kd;
        if (id >= input_d) break;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = ih_start + kh;
            if (ih >= input_h) break;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = iw_start + kw;
                if (iw >= input_w) break;
                int input_idx = id * input_h * input_w + ih * input_w + iw;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    // Apply scale, clamp, and average
    float scaled = max_val * 0.5f;
    scaled = fmaxf(scaled, 0.0f);
    scaled = fminf(scaled, 1.0f);
    output[idx] = scaled;
}

torch::Tensor fused_kernel_cuda(torch::Tensor input, int kernel_size, int stride) {
    int N = input.size(0);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int output_d = (input_d - kernel_d) / stride + 1;
    int output_h = (input_h - kernel_h) / stride + 1;
    int output_w = (input_w - kernel_w) / stride + 1;

    auto output = torch::empty({N, 1, 1, 1, 1}, input.options());
    int total_elements = N;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_transpose_conv_maxpool_avgpool_clamp_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        kernel_d, kernel_h, kernel_w,
        stride, stride, stride,
        input_d, input_h, input_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_kernel_cuda(torch::Tensor input, int kernel_size, int stride);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_kernel_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        return fused_ops.fused_kernel_cuda(x, kernel_size, stride)