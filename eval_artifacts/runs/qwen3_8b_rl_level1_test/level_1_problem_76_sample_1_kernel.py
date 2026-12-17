import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv1d with bias
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(
    const float* input, 
    const float* weight, 
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int kernel_size,
    int stride,
    int dilation,
    int input_length,
    int output_length
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= batch_size * output_length) return;

    int n = output_idx / output_length;
    int spatial_idx = output_idx % output_length;
    
    int start = spatial_idx * stride - (kernel_size - 1) * dilation / 2;
    float sum = 0.0f;

    for (int c = 0; c < in_channels; ++c) {
        for (int k = 0; k < kernel_size; ++k) {
            int input_pos = start + k * dilation;
            if (input_pos >= 0 && input_pos < input_length) {
                sum += input[n * in_channels * input_length + c * input_length + input_pos] * weight[c * kernel_size + k];
            }
        }
    }

    if (bias) {
        sum += bias[0];
    }

    output[output_idx] = sum;
}

torch::Tensor conv1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_length = input.size(2);
    int kernel_size = weight.size(0);
    int output_length = (input_length - (kernel_size - 1) * dilation) / stride + 1;
    int output_channels = weight.size(1);

    auto output = torch::empty({batch_size, output_channels, output_length}, input.options());
    
    int total_output = batch_size * output_length;
    const int block_size = 256;
    int grid_size = (total_output + block_size - 1) / block_size;
    
    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        kernel_size,
        stride,
        dilation,
        input_length,
        output_length
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int dilation);
"""

# Load the CUDA extension
conv1d_cuda = load_inline(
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
        return conv1d_cuda.conv1d_cuda(
            x,
            self.conv1d.weight,
            self.conv1d.bias if self.conv1d.bias is not None else torch.tensor([]),
            self.conv1d.stride[0],
            self.conv1d.dilation[0]
        )