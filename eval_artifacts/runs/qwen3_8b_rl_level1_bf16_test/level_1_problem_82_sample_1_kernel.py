import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void fused_depthwise_conv_kernel(const float* input, float* output, 
                                            int N, int C, int H_in, int W_in, 
                                            int H_out, int W_out, int kernel_size, 
                                            int stride, int padding, 
                                            const float* bias, bool has_bias) {
    int thread_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H_out * W_out;
    if (thread_idx >= total_elements) return;

    int n = thread_idx / (C * H_out * W_out);
    int remainder = thread_idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    int k_start = padding;
    int k_end = kernel_size + padding;
    float sum = 0.0f;

    for (int k = k_start; k < k_end; ++k) {
        int input_i = i + k;
        int input_j = j + k;
        if (input_i < H_in && input_j < W_in) {
            int input_idx = n * C * H_in * W_in + 
                            c * H_in * W_in + 
                            input_i * W_in + 
                            input_j;
            sum += input[input_idx];
        }
    }

    if (has_bias) {
        sum += bias[c];
    }

    output[thread_idx] = sum;
}

torch::Tensor fused_depthwise_conv_cuda(torch::Tensor input, int kernel_size, 
                                       int stride, int padding, bool has_bias, 
                                       torch::Tensor bias) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out, kernel_size,
        stride, padding, has_bias ? bias.const_data_ptr<float>() : nullptr, has_bias
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_conv_cuda(torch::Tensor input, int kernel_size, 
                                       int stride, int padding, bool has_bias, 
                                       torch::Tensor bias);
"""

fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_conv_cuda(x, 
                                                    self.conv2d.kernel_size[0], 
                                                    self.conv2d.stride[0], 
                                                    self.conv2d.padding[0], 
                                                    self.conv2d.bias is not None, 
                                                    self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0))