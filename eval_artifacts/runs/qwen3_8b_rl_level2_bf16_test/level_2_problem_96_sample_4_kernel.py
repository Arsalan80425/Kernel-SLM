import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_op_kernel(const float* input, float* output, 
                               int input_stride_d, int input_stride_h, int input_stride_w, int input_stride_c,
                               int output_stride_d, int output_stride_h, int output_stride_w, int output_stride_c,
                               int input_size, int output_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_size) return;

    int c = idx / (output_stride_d * output_stride_h * output_stride_w);
    int remainder = idx % (output_stride_d * output_stride_h * output_stride_w);
    int d = remainder / (output_stride_h * output_stride_w);
    remainder %= (output_stride_h * output_stride_w);
    int h = remainder / output_stride_w;
    int w = remainder % output_stride_w;

    int input_d = d * input_stride_d;
    int input_h = h * input_stride_h;
    int input_w = w * input_stride_w;
    int input_c = c * input_stride_c;

    int input_idx = input_c + input_d + input_h + input_w;
    if (input_idx < input_size) {
        output[idx] = input[input_idx] * scale;
    } else {
        output[idx] = 0.0f;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float scale) {
    int input_size = input.numel();
    int output_size = input_size / 8;

    auto output = torch::empty_like(input).view({-1, 8});
    int input_stride_c = input.stride(0);
    int input_stride_d = input.stride(1);
    int input_stride_h = input.stride(2);
    int input_stride_w = input.stride(3);

    int output_stride_c = output.stride(0);
    int output_stride_d = output.stride(1);
    int output_stride_h = output.stride(2);
    int output_stride_w = output.stride(3);

    const int block_size = 256;
    int grid_size = (output_size + block_size - 1) / block_size;

    fused_op_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_stride_c, input_stride_d, input_stride_h, input_stride_w,
        output_stride_c, output_stride_d, output_stride_h, output_stride_w,
        input_size, output_size
    );

    return output.view({-1});
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float scale);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(x, self.scale)
        x = self.maxpool(x)
        x = self.global_avg_pool(x)
        x = torch.clamp(x, min=self.clamp_min, max=self.clamp_max)
        return x