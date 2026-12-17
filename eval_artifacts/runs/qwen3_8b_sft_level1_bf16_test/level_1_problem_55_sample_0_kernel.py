import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = index / (C_out * H_out * W_out);
    int remaining = index % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input channel
    int c_in = c_out * C_in / C_out;
    int kernel_h_start = h_out * stride_h - padding_h;
    int kernel_w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    // Iterate over kernel elements
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = kernel_h_start + kh * dilation_h;
        if (h_in < 0 || h_in >= H_in) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = kernel_w_start + kw * dilation_w;
            if (w_in < 0 || w_in >= W_in) continue;

            // Calculate input position
            int input_idx = n * C_in * H_in * W_in + 
                          c_in * H_in * W_in + 
                          h_in * W_in + 
                          w_in;
            sum += input[input_idx] * weight[c_out * C_in / C_out * kernel_h * kernel_w + 
                                            kh * kernel_w + kw];
        }
    }

    // Apply bias if present
    if (bias) {
        sum += bias[c_out];
    }

    output[index] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    auto output = torch::empty({input.size(0), weight.size(0), 
                               (input.size(2) + 2*padding_h - dilation_h*(kernel_h-1) -1)/stride_h +1,
                               (input.size(3) + 2*padding_w - dilation_w*(kernel_w-1) -1)/stride_w +1},
                              input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input.size(0), input.size(1), input.size(2), input.size(3),
        weight.size(0), output.size(2), output.size(3),
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1],
            self.conv2d.groups
        )