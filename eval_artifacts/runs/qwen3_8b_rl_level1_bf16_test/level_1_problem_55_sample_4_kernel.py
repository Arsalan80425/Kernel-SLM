import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose2d CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, const float* weight, float* output,
                                        int N, int C_in, int H_in, int W_in,
                                        int C_out, int H_out, int W_out,
                                        int kernel_size, int stride, int padding,
                                        int dilation, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Decompose idx into output dimensions
    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input spatial positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;
    
    // Calculate sum over input channels and spatial positions
    float sum = 0.0f;
    for (int c = 0; c < C_in / groups; ++c) {
        int input_c = c_out * groups + c;
        int input_h_start = h_start;
        int input_w_start = w_start;

        // Apply dilation
        for (int i = 0; i < kernel_size; ++i) {
            int h_input = input_h_start + i * dilation;
            for (int j = 0; j < kernel_size; ++j) {
                int w_input = input_w_start + j * dilation;
                if (h_input >= 0 && h_input < H_in && w_input >= 0 && w_input < W_in) {
                    sum += input[input_c * H_in * W_in + h_input * W_in + w_input] * 
                           weight[(c_out * groups + c) * kernel_size * kernel_size + i * kernel_size + j];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);
    int groups = C_in / C_out;

    auto output = torch::empty({N, C_out, H_in + 2*padding, W_in + 2*padding}, input.options());
    int num_elements = N * C_out * output.size(2) * output.size(3);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, output.size(2), output.size(3),
        kernel_size, stride, padding, dilation, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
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
        return conv_transpose2d.conv_transpose2d_cuda(x, self.conv2d.weight, self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.dilation[0])