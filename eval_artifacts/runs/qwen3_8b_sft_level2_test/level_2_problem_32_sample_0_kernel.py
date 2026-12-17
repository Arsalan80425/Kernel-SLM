import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + Scale + Min
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_conv_scale_min_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B, int C, int H, int W,
    int kernel_size, float scale_factor,
    int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H * W) return;

    int n = idx / (H * W);
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = INFINITY;
    for (int c = 0; c < C; ++c) {
        int input_n = n;
        int input_c = c;
        int input_h = h;
        int input_w = w;

        float val = 0.0f;
        for (int i = 0; i < kernel_size; ++i) {
            int input_h_start = input_h - i;
            if (input_h_start < 0) continue;
            val += input[input_n * input_stride_n + input_c * input_stride_c + input_h_start * input_stride_h + input_w * input_stride_w];
        }
        val = val / kernel_size;

        if (bias) val += bias[c];
        val *= scale_factor;

        min_val = fminf(min_val, val);
    }

    output[n * output_stride_n + 0 * output_stride_c + h * output_stride_h + w * output_stride_w] = min_val;
}

torch::Tensor fused_conv_scale_min_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scale_factor,
    int kernel_size
) {
    auto input_strides = input.strides();
    auto output = torch::empty({input.size(0), 1, input.size(2), input.size(3)}, input.options());

    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int block_size = 256;
    int grid_size = (B * H * W + block_size - 1) / block_size;

    fused_conv_scale_min_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>() if bias.defined() else nullptr,
        output.mutable_data_ptr<float>(),
        B, C, H, W,
        kernel_size, scale_factor,
        input_strides[0], input_strides[1], input_strides[2], input_strides[3],
        output.strides()[0], output.strides()[1], output.strides()[2], output.strides()[3]
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_scale_min_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scale_factor,
    int kernel_size
);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_scale_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_conv_scale_min_cuda(
            x,
            self.conv.weight,
            self.conv.bias if self.conv.bias is not None else torch.tensor([]),
            self.scale_factor,
            self.conv.kernel_size[0]
        )