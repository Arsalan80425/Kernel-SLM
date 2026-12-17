import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 1D convolution
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                              int batch_size, int in_channels, int out_channels, int input_length, 
                              int kernel_size, int output_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_length) return;

    int batch = idx / (out_channels * output_length);
    int remaining = idx % (out_channels * output_length);
    int channel_out = remaining / output_length;
    int pos = remaining % output_length;

    int start = pos;
    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        int input_pos = start + i;
        if (input_pos >= 0 && input_pos < input_length) {
            int input_batch = batch;
            int input_channel = channel_out;
            int input_length_idx = input_pos;
            sum += input[input_batch * in_channels * input_length + input_channel * input_length + input_length_idx] * 
                   weight[channel_out * in_channels * kernel_size + input_channel * kernel_size + i];
        }
    }

    if (bias) {
        sum += bias[channel_out];
    }

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int output_length = input_length - kernel_size + 1;

    auto output = torch::empty({batch_size, weight.size(0), output_length}, input.options());

    int total_elements = batch_size * weight.size(0) * output_length;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        input_length,
        kernel_size,
        output_length
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size);
"""

# Load the CUDA extension
conv1d_extension = load_inline(
    name='conv1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_extension.conv1d_cuda(x, self.conv1d.weight, self.conv1d.bias if self.conv1d.bias is not None else torch.tensor([], device=x.device), self.conv1d.kernel_size[0])