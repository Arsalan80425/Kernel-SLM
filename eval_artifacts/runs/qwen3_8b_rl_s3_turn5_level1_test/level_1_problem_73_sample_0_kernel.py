import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;

    int c_in = c_out * in_channels / out_channels;
    int kernel_offset = (c_out % groups) * (in_channels / groups) * kernel_d * kernel_h * kernel_w;

    int output_d = (b * out_channels + c_out) / (in_channels / groups) * stride_d + output_padding_d - padding_d;
    int output_h = (b * out_channels + c_out) % (in_channels / groups) * stride_h + output_padding_h - padding_h;
    int output_w = (b * out_channels + c_out) % (in_channels / groups) * stride_w + output_padding_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; kd++) {
        int input_d = output_d - kd;
        if (input_d < 0 || input_d >= input.size(2)) continue;
        for (int kh = 0; kh < kernel_h; kh++) {
            int input_h = output_h - kh;
            if (input_h < 0 || input_h >= input.size(3)) continue;
            for (int kw = 0; kw < kernel_w; kw++) {
                int input_w = output_w - kw;
                if (input_w < 0 || input_w >= input.size(4)) continue;
                int input_idx = b * in_channels * input.size(2) * input.size(3) * input.size(4) +
                                c_in * input.size(2) * input.size(3) * input.size(4) +
                                input_d * input.size(3) * input.size(4) +
                                input_h * input.size(4) +
                                input_w;
                int weight_idx = kernel_offset + kd * kernel_h * kernel_w + kh * kernel_w + kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    auto output = torch::empty({input.size(0), weight.size(0), input.size(2) + output_padding_d*2 - padding_d,
                                input.size(3) + output_padding_h*2 - padding_h,
                                input.size(4) + output_padding_w*2 - padding_w}, input.options());

    int num_blocks = (output.numel() + 255) / 256;
    conv_transpose3d_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        output.size(0),
        input.size(1),
        weight.size(0),
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        groups
    );
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv_transpose3d.weight
        bias = self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([])
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            weight,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.kernel_size[1],
            self.conv_transpose3d.kernel_size[2],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.stride[1],
            self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.padding[1],
            self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.output_padding[1],
            self.conv_transpose3d.output_padding[2],
            self.conv_transpose3d.groups
        )