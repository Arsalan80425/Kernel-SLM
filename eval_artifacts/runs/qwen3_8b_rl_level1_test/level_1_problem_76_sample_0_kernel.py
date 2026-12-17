import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 1D convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(
    const float* input, const float* weight, float* output,
    const float* bias, int batch_size, int in_channels,
    int out_channels, int input_length, int kernel_size,
    int stride, int dilation, int padding) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    int b = idx / (out_channels * output_length);
    int remaining = idx % (out_channels * output_length);
    int c_out = remaining / output_length;
    int l_out = remaining % output_length;

    int start_l = l_out * stride - padding;
    int end_l = start_l + kernel_size * dilation;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int l_in = start_l + i * dilation;
        if (l_in >= 0 && l_in < input_length) {
            for (int c_in = 0; c_in < in_channels; ++c_in) {
                sum += input[b * in_channels * input_length + c_in * input_length + l_in];
            }
        }
    }

    sum *= weight[c_out * in_channels];
    sum += (bias ? bias[c_out] : 0.0f);

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int dilation, int padding) {
    
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({batch_size, weight.size(0), output_length}, input.options());
    int total_elements = batch_size * weight.size(0) * output_length;
    
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(),
        output.data_ptr<float>(), bias ? bias.data_ptr<float>() : nullptr,
        batch_size, in_channels, weight.size(0), input_length,
        kernel_size, stride, dilation, padding
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int stride, int dilation, int padding);
"""

# Compile and load the CUDA extension
conv_ext = load_inline(
    name='conv1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_ext.conv1d_cuda(
            x, self.conv1d.weight, self.conv1d.bias,
            self.conv1d.stride[0], self.conv1d.dilation[0], self.conv1d.padding[0]
        )