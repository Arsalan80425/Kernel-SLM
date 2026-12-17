import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused depthwise and pointwise convolutions
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int batch_size
) {
    int batch = blockIdx.x;
    int spatial_idx = blockIdx.y;
    int channels = blockIdx.z;

    if (batch >= batch_size || spatial_idx >= output_h * output_w || channels >= out_channels) {
        return;
    }

    int i = spatial_idx / output_w;
    int j = spatial_idx % output_w;

    float sum = 0.0f;

    for (int c = 0; c < in_channels; ++c) {
        int input_start_h = i * stride_h - padding_h;
        int input_start_w = j * stride_w - padding_w;
        int end_h = input_start_h + kernel_h;
        int end_w = input_start_w + kernel_w;

        if (input_start_h < 0 || end_h > input_h || input_start_w < 0 || end_w > input_w) {
            continue;
        }

        for (int dh = 0; dh < kernel_h; ++dh) {
            for (int dw = 0; dw < kernel_w; ++dw) {
                int input_h_idx = input_start_h + dh;
                int input_w_idx = input_start_w + dw;
                int input_idx = batch * in_channels * input_h * input_w + c * input_h * input_w + input_h_idx * input_w + input_w_idx;
                sum += input[input_idx] * depthwise_weights[c * in_channels + c];
            }
        }
    }

    int output_idx = batch * out_channels * output_h * output_w + channels * output_h * output_w + i * output_w + j;
    output[output_idx] = sum * pointwise_weights[channels];
}

torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    int kernel_size,
    int stride,
    int padding
) {
    int in_channels = input.size(1);
    int out_channels = pointwise_weights.size(0);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding - kernel_size) / stride + 1;
    int output_w = (input_w + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), out_channels, output_h, output_w}, input.options());

    int grid_size = input.size(0) * output_h * output_w;
    int block_size = 1;

    fused_depthwise_pointwise_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        depthwise_weights.data_ptr<float>(),
        pointwise_weights.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        kernel_size,
        stride,
        stride,
        padding,
        padding,
        input_h,
        input_w,
        output_h,
        output_w,
        input.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    int kernel_size,
    int stride,
    int padding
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
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0]
        )