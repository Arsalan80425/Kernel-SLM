import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + multiply + two global average pools
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    float multiplier,
    int N, int C, int H, int W,
    int out_channels, int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * out_channels) return;

    int n = index / out_channels;
    int oc = index % out_channels;

    int h = (n * H + oc * stride_h - padding_h) / stride_h;
    int w = (n * W + oc * stride_w - padding_w) / stride_w;

    int start_h = h * stride_h - padding_h + output_padding_h;
    int start_w = w * stride_w - padding_w + output_padding_w;

    int sum = 0;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_h = start_h + kh;
            int input_w = start_w + kw;
            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                int input_idx = n * C * H * W + oc * H * W + input_h * W + input_w;
                sum += input[input_idx];
            }
        }
    }

    sum *= multiplier;
    sum /= (kernel_h * kernel_w);
    sum /= (kernel_h * kernel_w);

    int output_idx = n * out_channels + oc;
    output[output_idx] = sum;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float multiplier,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
) {
    auto input_contig = input.contiguous();
    auto output = torch::empty({input_contig.size(0), weight.size(0)}, input_contig.options());

    int N = input_contig.size(0);
    int C = input_contig.size(1);
    int H = input_contig.size(2);
    int W = input_contig.size(3);
    int out_channels = weight.size(0);

    int total_elements = N * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        multiplier,
        N, C, H, W,
        out_channels, kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float multiplier,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.multiplier,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1]
        )