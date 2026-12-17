import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B,
    int C,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H * W) return;

    // Calculate output indices
    int b = idx / (C * H * W);
    int rem = idx % (C * H * W);
    int c = rem / (H * W);
    rem = rem % (H * W);
    int h_out = rem / W;
    int w_out = rem % W;

    // Calculate input window start indices
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    // Compute sum over kernel window
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_in_start + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int input_idx = b * C * H * W + c * H * W + h_in * W + w_in;
                sum += input[input_idx] * weight[kh * kernel_size + kw];
            }
        }
    }

    if (bias) {
        sum += bias[c];
    }

    output[idx] = sum;
}

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding
) {
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int kernel_size = weight.size(0);
    int out_H = (H + 2 * padding - kernel_size) / stride + 1;
    int out_W = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({B, C, out_H, out_W}, input.options());

    int total_elements = B * C * out_H * out_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, H, W,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Compile and load the CUDA extension
fused_conv_cuda = load_inline(
    name='fused_conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv_cuda.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )