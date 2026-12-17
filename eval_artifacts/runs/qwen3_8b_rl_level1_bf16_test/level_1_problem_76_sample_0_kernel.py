import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Conv1d kernel
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, float* output, 
                              int batch_size, int in_channels, int out_channels,
                              int input_length, int kernel_size, int stride, int dilation,
                              int output_length, bool has_bias, const float* bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output = batch_size * out_channels * output_length;
    if (idx >= total_output) return;

    // Calculate output indices
    int batch = idx / (out_channels * output_length);
    int remainder = idx % (out_channels * output_length);
    int channel = remainder / output_length;
    int output_pos = remainder % output_length;

    // Calculate start position in input
    int start = batch * in_channels * input_length + channel * input_length + output_pos * stride;
    start = start + dilation * (kernel_size - 1) / 2;  // Center alignment

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        int input_pos = start + i * dilation;
        if (input_pos >= 0 && input_pos < input_length) {
            sum += input[input_pos] * weight[i];
        }
    }

    if (has_bias) sum += bias[channel];
    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int dilation, bool has_bias, torch::Tensor bias) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int kernel_size = weight.size(0);
    int output_length = (input_length - kernel_size) / stride + 1;
    
    auto output = torch::empty({batch_size, weight.size(1), output_length}, input.options());
    
    int total_elements = batch_size * weight.size(1) * output_length;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, weight.size(1),
        input_length, kernel_size, stride, dilation,
        output_length, has_bias, bias.const_data_ptr<float>()
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int dilation, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
conv1d_extension = load_inline(
    name='conv1d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_extension.conv1d_cuda(
            x, 
            self.conv1d.weight, 
            self.conv1d.stride[0], 
            self.conv1d.dilation[0], 
            self.conv1d.bias is not None,
            self.conv1d.bias if self.conv1d.bias is not None else torch.empty(0)
        )